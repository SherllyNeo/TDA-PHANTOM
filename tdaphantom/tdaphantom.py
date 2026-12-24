import numpy as np
import warnings
from tdaphantom.hypothesis_tests.universal_null_tests.universal_null_hypothesis_test import UNTest
from tdaphantom.hypothesis_tests.bottleneck_distance_tests.bottleneck_distance_test import BNTest
import matplotlib.pyplot as plt
from ripser import ripser
import pickle
import os
from tdaphantom.display.display import DisplayPersistenceDiagram, DisplaySignificancePersistenceDiagram


class Phantom:
    """
    Persistence diagram container.

    point_cloud : np.ndarray
        Either an (n, d) point cloud or an (n, n) distance matrix.

    is_distance_matrix : bool
        Set True when point_cloud is a distance matrix.

    dgms : dict[int, np.ndarray]
        Persistence diagrams keyed by homological dimension.
        Each value has shape (n, 2) — columns are [birth, death].
        Populated by calculate_dgms_from_point_cloud.
    """

    def __init__(
        self,
        point_cloud: np.ndarray,
        is_distance_matrix: bool = False,
    ):
        self.pc: np.ndarray = point_cloud
        self.is_dist: bool = is_distance_matrix
        self.dgms: dict[int, np.ndarray] = {}
        self._cached_results: dict = {}
        self.k: int = None

        self.allowed_methods: list[str] = [
            "universal_null",
            "universal_null:median",
            "universal_null:mean",
            "bottleneck",
            "bottleneck:subsample",
            "bottleneck:subsample_kdtree",
            # "bottleneck:shells",
            # "bottleneck:density",
            # "bottleneck:concentration",
        ]
        self.allowed_methods_descriptions: dict[str, str] = {
            "universal_null":           "Alias for universal_null:median.",
            "universal_null:median":    "Assumes noise follows a Gumbel distribution (Bobrowski & Skraba); uses median normalisation.",
            "universal_null:mean":      "Assumes noise follows a Gumbel distribution (Bobrowski & Skraba); uses mean normalisation.",
            "bottleneck":               "Alias for bottleneck:subsample. All bottleneck methods aim to bound the bottleneck distance between your samples diagram and the ideal hypothetical diagram using confidence intervals. This is how the hypothesis test is designed.",
            "bottleneck:subsample":     "Bootstrap confidence band via subsampling (Fasy et al.).",
            "bottleneck:subsample_kdtree":     "Bootstrap confidence band via subsampling (Fasy et al.) using kde for efficency.",
            # "bottleneck:shells":        "Bottleneck test using shell decomposition.",
            # "bottleneck:density":       "Bottleneck test using density estimation.",
            # "bottleneck:concentration": "Bottleneck test using concentration inequalities.",
        }
        self.defaults = {
            "universal_null":           {"correction_strategy": None, "max_threshold": None, "max_depth": 1000},
            "universal_null:median":    {"correction_strategy": None, "max_threshold": None, "max_depth": 1000},
            "universal_null:mean":      {"correction_strategy": None, "max_threshold": None, "max_depth": 1000},
            "bottleneck":               {"max_depth": 50, "b_multiplier": 3.5},
            "bottleneck:subsample":     {"max_depth": 50, "b_multiplier": 3.5},
            "bottleneck:subsample_kdtree":     {"max_depth": 50, "b_multiplier": 1},
            "bottleneck:shells":        {"max_depth": 50, "b_multiplier": 3.5},
            "bottleneck:density":       {"max_depth": 50, "b_multiplier": 3.5},
            "bottleneck:concentration": {"max_depth": 50, "b_multiplier": 3.5},
        }

    def __repr__(self) -> str:
        sizes = {k: len(v) for k, v in self.dgms.items()}
        return (
            f"Phantom("
            f"n_points={len(self.pc)}, "
            f"is_distance_matrix={self.is_dist}, "
            f"computed_dims={list(self.dgms.keys())}, "
            f"diagram_sizes={sizes})"
        )

    def calculate_dgms_from_point_cloud(
        self,
        point_cloud: np.ndarray = None,
        is_distance_matrix: bool = None,
        max_dim: int = None,
        max_eps: float = None,
        k: int = None,
    ) -> dict[int, np.ndarray]:
        """
        point_cloud : np.ndarray, optional
            Overrides self.pc when provided.
        is_distance_matrix : bool, optional
            Overrides self.is_dist when provided.
        max_dim : int, optional
            Highest homological dimension to compute.
            Defaults to k if given, otherwise 1.
        max_eps : float, optional
            Maximum edge length / filtration threshold.
            Defaults to the diameter of the data.
        k : int, optional
            sets max_dim when max_dim is not
            explicitly supplied.
        """
        if point_cloud is None:
            point_cloud = self.pc
        if is_distance_matrix is None:
            is_distance_matrix = self.is_dist
        if max_dim is None:
            max_dim = k if k is not None else 1
        if max_eps is None:
            max_eps = np.inf  # ripser handles inf safely via its internal algorithms

        result = ripser(
            point_cloud,
            maxdim=max_dim,
            # thresh=max_eps,
            distance_matrix=is_distance_matrix,
        )

        self.dgms = {}
        for dim, dgm in enumerate(result["dgms"]):
            if len(dgm) == 0:
                self.dgms[dim] = np.empty((0, 2))
            else:
                dgm = np.array(dgm, dtype=float)
                # Remove potential degenerate bars (numerical artefacts)
                self.dgms[dim] = dgm[dgm[:, 1] > dgm[:, 0]]

        self.max_eps = max_eps
        return self.dgms

    def display_dgms(
        self,
        dgms: np.ndarray = None,
        plot: str = "both",
    ) -> None:
        """
        Plot the computed persistence diagrams.

        Each homological dimension is drawn in a distinct colour.  Call
        calculate_dgms_from_point_cloud before this method or pass in a diagram.

        plot : str
            "diagram"  — persistence diagram only (birth vs death).
            "barcode"  — barcode only (one horizontal bar per feature).
            "both"     — diagram and barcode side by side (default).
        """
        if not self.dgms:
            if dgms is None:
                raise ValueError(
                    "No persistence diagrams found. "
                    "Call calculate_dgms_from_point_cloud first."
                    "Or pass in your own diagram with the form {0: dgm_0, 1: dgm_2, ...}"
                )
        if plot not in ("diagram", "barcode", "both"):
            raise ValueError(
                f"plot must be 'diagram', 'barcode', or 'both', got {plot!r}."
            )

        DisplayPersistenceDiagram(
            point_cloud=self.pc,
            is_distance_matrix=self.is_dist,
            dgms=self.dgms,
            plot=plot,
            save_fpath=f"Persistence_diagram_H{self.k}.png",
        ).main()

    def _get_options(self, method_name: str, methods: list, options: list) -> dict:
        aliases = {
            "universal_null": "universal_null:median",
            "bottleneck":     "bottleneck:subsample",
        }
        lookup = aliases.get(method_name, method_name)
        idx = next((i for i, m in enumerate(methods)
                   if aliases.get(m, m) == lookup), None)
        user_opts = (
            options[idx]
            if idx is not None
            and options is not None
            and idx < len(options)
            and options[idx] is not None
            else {}
        )
        return {**self.defaults[method_name], **user_opts}

    def hypothesis_test(
        self,
        alpha: float = 0.05,
        methods: list[str] = None,
        options: list[dict] = None,
        k: int = 1,
    ) -> dict:
        """
        Run significance tests on the persistence diagram for dimension k.

        Requires calculate_dgms_from_point_cloud to have been called with
        max_dim >= k (or equivalently k >= k).

        alpha : float
            Significance level in (0, 1).  Default 0.05.
        methods : list[str], optional
            One or more of self.allowed_methods.
            Defaults to ["universal_null", "bottleneck"].
        options : list[dict], optional
            Per-method advanced options. Each entry corresponds to the method
            at the same index in methods. Pass None for a method to use defaults.
        k : int
            Homological dimension to test.  Default 1.
        """
        if not isinstance(k, int) or k < 0:
            raise TypeError(
                f"k must be a non-negative integer homological dimension, got {k!r}."
            )
        if not isinstance(alpha, float):
            raise TypeError(
                f"alpha must be a float, got {type(alpha).__name__}."
            )
        if alpha <= 0 or alpha >= 1:
            raise ValueError(
                f"alpha must be strictly between 0 and 1, got {alpha}."
            )

        if methods is None:
            methods = ["universal_null", "bottleneck"]

        invalid = [m for m in methods if m not in self.allowed_methods]
        if invalid:
            raise ValueError(
                f"Unknown method(s): {invalid}. "
                f"Allowed methods: {self.allowed_methods}."
            )

        if k not in self.dgms:
            raise ValueError(
                f"No persistence diagram found for dimension k={k}. "
                f"Call calculate_dgms_from_point_cloud(k={k}) first."
            )

        self.k = k
        dgm_k = self.dgms[k]
        results = {}

        if "universal_null" in methods or "universal_null:median" in methods:
            mname = "universal_null:median" if "universal_null:median" in methods else "universal_null"
            opts = self._get_options(mname, methods, options)
            test = UNTest(
                dgm=dgm_k,
                k=k,
                alpha=alpha,
                method="universal_null:median",
                options=opts,
            )
            results["universal_null:median"] = test.results()

        if "universal_null:mean" in methods:
            opts = self._get_options("universal_null:mean", methods, options)
            test = UNTest(
                dgm=dgm_k,
                k=k,
                alpha=alpha,
                method="universal_null:mean",
                options=opts,
            )
            results["universal_null:mean"] = test.results()

        if "bottleneck" in methods or "bottleneck:subsample" in methods:
            mname = "bottleneck:subsample" if "bottleneck:subsample" in methods else "bottleneck"
            opts = self._get_options(mname, methods, options)
            test = BNTest(
                point_cloud=self.pc,
                dgm=dgm_k,
                alpha=alpha,
                method="bottleneck:subsample",
                is_distance_matrix=self.is_dist,
                options=opts,
            )
            results["bottleneck:subsample"] = test.results()

        if "bottleneck:subsample_kdtree" in methods:
            opts = self._get_options(
                "bottleneck:subsample_kdtree", methods, options)
            test = BNTest(
                point_cloud=self.pc,
                dgm=dgm_k,
                alpha=alpha,
                method="bottleneck:subsample_kdtree",
                is_distance_matrix=self.is_dist,
                options=opts,
            )
            results["bottleneck:subsample_kdtree"] = test.results()

        if "bottleneck:shells" in methods:
            opts = self._get_options("bottleneck:shells", methods, options)
            test = BNTest(
                point_cloud=self.pc,
                dgm=dgm_k,
                alpha=alpha,
                method="bottleneck:shells",
                is_distance_matrix=self.is_dist,
                options=opts,
            )
            results["bottleneck:shells"] = test.results()

        if "bottleneck:density" in methods:
            opts = self._get_options("bottleneck:density", methods, options)
            test = BNTest(
                point_cloud=self.pc,
                dgm=dgm_k,
                alpha=alpha,
                method="bottleneck:density",
                is_distance_matrix=self.is_dist,
                options=opts,
            )
            results["bottleneck:density"] = test.results()

        if "bottleneck:concentration" in methods:
            opts = self._get_options(
                "bottleneck:concentration", methods, options)
            test = BNTest(
                point_cloud=self.pc,
                dgm=dgm_k,
                alpha=alpha,
                method="bottleneck:concentration",
                is_distance_matrix=self.is_dist,
                options=opts,
            )
            results["bottleneck:concentration"] = test.results()

        self._cached_results = results
        return results

    def display_results(
        self,
        results: dict = None,
        method: str = "all",
        plot: str = "both",
    ) -> None:
        """
        Visualise hypothesis test results.

        results : dict, optional
            Output of hypothesis_test.  Uses the most recent cached run
            when omitted.
        method : str
            Which method to plot, or "all" for every method in results.
        plot : str
            "diagram", "barcode", or "both".
        """
        if results is None:
            if not self._cached_results:
                raise ValueError(
                    "No results to display. Pass a results dict or call "
                    "hypothesis_test first."
                )
            results = self._cached_results

        if not isinstance(results, dict):
            raise ValueError(
                "results must be a dict returned by hypothesis_test.")

        if plot not in ("diagram", "barcode", "both"):
            raise ValueError(
                f"plot must be 'diagram', 'barcode', or 'both', got {plot!r}."
            )

        DisplaySignificancePersistenceDiagram(
            results=results,
            method=method,
            plot=plot,
            k=self.k,
            # save_fpath=f"Hypothesis_test_results_H{self.k}.png", # TODO: RM < allow user to specify save path from method call?
        ).main()

    def save(self, path: str) -> None:
        """
        Save the Phantom instance to disk using pickle.
        """
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"Saved Phantom to {path}")

    @classmethod
    def load(cls, path: str) -> "Phantom":
        """
        Load a Phantom instance from disk.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"No Phantom file found at {path!r}.")
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(
                f"Loaded object is {type(obj).__name__}, expected Phantom."
            )
        print(f"Loaded Phantom from {path}")
        return obj
