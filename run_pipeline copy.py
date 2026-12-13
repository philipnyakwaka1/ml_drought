# import argparse
# import os
# from pathlib import Path
# from typing import Callable, Dict, List, Optional, Tuple

# from src.preprocessor.utils import check_raw_files

# from src.preprocessor import (
#     CHIRPSPreprocessor,
#     ERA5LandPreprocessor,
#     ERA5LandSoilTypePreprocessor,
#     MODISNDVIPreprocessor,
#     SRTMPreprocessor,
#     MODISLSTPreprocessor,
#     MODISPETPreprocessor,
#     SoilGridsPreprocessor,
#     BasePreProcessor,
# )

# DATASETS = (
#     "chirps",
#     "modis_ndvi",
#     "modis_lst",
#     "modis_pet",
#     "srtm",
#     "era5_land",
#     "era5_land_slt",
#     "soilgrids",
# )
# REGRID_REQUIRED_DATASETS = {"modis_ndvi", "modis_lst", "modis_pet"}

# TASKS = ("preprocess", "engineer", "ealstm", "analysis")

# def _available_cpus() -> int:
#     """Return available CPU worker count across Linux/Colab and local OSes."""
#     if hasattr(os, "sched_getaffinity"):
#         return max(1, len(os.sched_getaffinity(0)))
#     return max(1, os.cpu_count() or 1)


# def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
#     """Parse and validate positional CLI arguments."""
#     parser = argparse.ArgumentParser(
#         usage="python run_pipeline.py <data_folder> <task> [dataset_name] [regrid]",
#         description="Run preprocessing, feature engineering, EA-LSTM training, or analysis.",
#     )
#     parser.add_argument(
#         "data_folder",
#         type=Path,
#         help="Root data directory containing raw/, GEE_Exports/, interim/, and features/.",
#     )
#     parser.add_argument(
#         "task",
#         choices=TASKS,
#         help="Pipeline task to execute.",
#     )
#     parser.add_argument(
#         "dataset_name",
#         nargs="?",
#         choices=DATASETS,
#         default=None,
#         help="Dataset name (required when task is 'preprocess').",
#     )
#     parser.add_argument(
#         "regrid",
#         nargs="?",
#         type=Path,
#         default=None,
#         help="Optional path to reference NetCDF grid for spatial regridding.",
#     )

#     args = parser.parse_args(argv)

#     if not args.data_folder.exists():
#         parser.error(f"Data path does not exist: {args.data_folder}")

#     if args.regrid is not None and not args.regrid.exists():
#         parser.error(f"Regrid path does not exist: {args.regrid}")

#     if args.task == "preprocess":
#         if args.dataset_name is None:
#             parser.error(
#                 f"Please specify a dataset name for preprocessing. Choose from: {', '.join(DATASETS)}"
#             )
#         if args.dataset_name in REGRID_REQUIRED_DATASETS and args.regrid is None:
#             parser.error(
#                 f"A reference grid path (<regrid>) is required for '{args.dataset_name}'."
#             )

#     return args


# def preprocess(
#     data_folder: Path,
#     dataset_name: str,
#     regrid: Optional[Path] = None,
#     subset_str: str = "kenya",
# ) -> Path:
#     """Validate raw GEE exports and run dataset-specific preprocessing."""
#     n_workers = 1 if regrid is not None else _available_cpus()

#     registry: Dict[
#         str,
#         Tuple[Callable[[], BasePreProcessor], Callable[[BasePreProcessor], Path]],
#     ] = {
#         "chirps": (
#             lambda: CHIRPSPreprocessor(data_folder=data_folder),
#             lambda p: p.preprocess(
#                 subset_str=subset_str,
#                 regrid=regrid,
#                 regrid_method="bilinear" if regrid else None,
#                 n_processes=n_workers,
#                 cleanup=False,
#             ),
#         ),
#         "modis_ndvi": (
#             lambda: MODISNDVIPreprocessor(data_folder=data_folder),
#             lambda p: p.preprocess(
#                 subset_str=subset_str,
#                 regrid=regrid,
#                 regrid_method="bilinear" if regrid else None,
#                 rolling_window=3,
#                 reference_period=("2002", "2019"),
#                 cleanup=False,
#             ),
#         ),
#         "modis_lst": (
#             lambda: MODISLSTPreprocessor(data_folder=data_folder),
#             lambda p: p.preprocess(
#                 subset_str=subset_str,
#                 regrid=regrid,
#                 regrid_method="bilinear" if regrid else None,
#                 n_processes=1,
#                 cleanup=False,
#             ),
#         ),
#         "modis_pet": (
#             lambda: MODISPETPreprocessor(data_folder=data_folder),
#             lambda p: p.preprocess(
#                 subset_str=subset_str,
#                 regrid=regrid,
#                 regrid_method="bilinear" if regrid else None,
#                 n_processes=1,
#                 cleanup=False,
#             ),
#         ),
#         "srtm": (
#             lambda: SRTMPreprocessor(data_folder=data_folder),
#             lambda p: p.preprocess(
#                 subset_str=subset_str,
#                 regrid=regrid,
#                 regrid_method="bilinear" if regrid else None,
#                 clean_weights=False,
#             ),
#         ),
#         "era5_land": (
#             lambda: ERA5LandPreprocessor(data_folder=data_folder),
#             lambda p: p.preprocess(
#                 subset_str=subset_str,
#                 regrid=regrid,
#                 regrid_method="bilinear" if regrid else None,
#                 n_processes=n_workers,
#                 cleanup=False,
#             ),
#         ),
#         "era5_land_slt": (
#             lambda: ERA5LandSoilTypePreprocessor(data_folder=data_folder),
#             lambda p: p.preprocess(
#                 subset_str=subset_str,
#                 regrid=regrid,
#                 regrid_method="nearest_s2d" if regrid else None,
#             ),
#         ),
#         "soilgrids": (
#             lambda: SoilGridsPreprocessor(data_folder=data_folder),
#             lambda p: p.preprocess(
#                 subset_str=subset_str,
#                 regrid=regrid,
#                 regrid_method="bilinear" if regrid else None,
#             ),
#         ),
#     }

#     if dataset_name not in registry:
#         raise ValueError(f"Unknown dataset name: {dataset_name}")

#     build_preprocessor, run_preprocessor = registry[dataset_name]
#     preprocessor = build_preprocessor()

#     check_raw_files(
#         preprocessor.dataset,
#         preprocessor.raw_folder / preprocessor.dataset,
#         preprocessor.gee_exports / preprocessor.dataset,
#     )

#     output_path = run_preprocessor(preprocessor)
#     print(f"Preprocessing completed for {dataset_name}. Output saved to: {output_path}")
#     return output_path


# def main(argv: Optional[List[str]] = None) -> None:
#     args = parse_args(argv)

#     if args.task == "preprocess":
#         preprocess(
#             data_folder=args.data_folder,
#             dataset_name=args.dataset_name,
#             regrid=args.regrid,
#         )
#     else:
#         print(f"Task '{args.task}' is not implemented yet.")


# if __name__ == "__main__":
#     main()



# # import os
# # import sys
# # from pathlib import Path
# # from src.preprocessor.utils import check_raw_files
# # from src.preprocessor import (
# #     CHIRPSPreprocessor,
# #     MODISNDVIPreprocessor,
# #     SRTMPreprocessor,
# #     ERA5LandPreprocessor,
# #     ERA5LandSoilTypePreprocessor,
# # )

# # # Usage: python run_pipeline.py <data_folder> <task: preprocess, engineer, ealstm, analysis> <dataset_name: optional> <regrid: optional>

# # tasks = ["preprocess", "engineer", "ealstm", "analysis"]
# # datasets = ["chirps", "modis_ndvi", "srtm", "era5_land", "era5_land_slt"]

# # # Check command-line arguments
# # data_folder = Path(sys.argv[1]) if len(sys.argv) > 1 else None
# # task = sys.argv[2] if len(sys.argv) > 2 else None
# # dataset_name = sys.argv[3] if len(sys.argv) > 3 else None
# # regrid = Path(sys.argv[4]) if len(sys.argv) > 4 else None

# # if task and task not in tasks:
# #     print(f"Invalid task: {task}. Please choose from {tasks}")
# #     sys.exit(1)

# # if dataset_name and dataset_name not in datasets:
# #     print(f"Invalid dataset name: {dataset_name}. Please choose from {datasets}")
# #     sys.exit(1)

# # if data_folder and not Path(data_folder).exists():
# #     print(f"Data path does not exist: {data_folder}")
# #     sys.exit(1)

# # if regrid and not regrid.exists():
# #     print(f"Regrid path does not exist: {regrid}")
# #     sys.exit(1)

# # def preprocess(data_folder, dataset_name):
# #     if dataset_name == "chirps":
# #         preprocessor = CHIRPSPreprocessor(data_folder=data_folder)
# #         check_raw_files(dataset_name, preprocessor.raw_folder / dataset_name,
# #                          preprocessor.gee_exports / dataset_name)
# #         output_path = preprocessor.preprocess(
# #             subset_str="kenya",
# #             regrid=regrid,
# #             regrid_method="bilinear" if regrid else None,
# #             n_processes=1 if regrid else len(os.sched_getaffinity(0)),
# #             cleanup=False,
# #         )
# #     elif dataset_name == "modis_ndvi":
# #         preprocessor = MODISNDVIPreprocessor(data_folder=data_folder)
# #         check_raw_files(
# #             preprocessor.dataset,
# #             preprocessor.raw_folder / preprocessor.dataset,
# #             preprocessor.gee_exports / preprocessor.dataset,
# #         )
# #         output_path = preprocessor.preprocess(
# #             subset_str="kenya",
# #             regrid=regrid,
# #             regrid_method="bilinear" if regrid else None,
# #             rolling_window=3,
# #             reference_period=('2002', '2019'),
# #             cleanup=False,
# #         )
# #     elif dataset_name == "srtm":
# #         preprocessor = SRTMPreprocessor(data_folder=data_folder)
# #         check_raw_files(
# #             dataset_name,
# #             preprocessor.raw_folder / dataset_name,
# #             preprocessor.gee_exports / dataset_name,
# #         )
# #         output_path = preprocessor.preprocess(
# #             subset_str="kenya",
# #             regrid=regrid,
# #             regrid_method="bilinear" if regrid else None,
# #             clean_weights=False,
# #         )
# #     elif dataset_name == "era5_land":
# #         preprocessor = ERA5LandPreprocessor(data_folder=data_folder)
# #         check_raw_files(
# #             preprocessor.dataset,
# #             preprocessor.raw_folder / preprocessor.dataset,
# #             preprocessor.gee_exports / preprocessor.dataset,
# #         )
# #         output_path = preprocessor.preprocess(
# #             subset_str="kenya",
# #             regrid=regrid,
# #             regrid_method="bilinear" if regrid else None,
# #             n_processes=1 if regrid else len(os.sched_getaffinity(0)),
# #             cleanup=False,
# #         )
# #     elif dataset_name == "era5_land_slt":
# #         preprocessor = ERA5LandSoilTypePreprocessor(data_folder=data_folder)
# #         check_raw_files(
# #             preprocessor.dataset,
# #             preprocessor.raw_folder / preprocessor.dataset,
# #             preprocessor.gee_exports / preprocessor.dataset,
# #         )
# #         output_path = preprocessor.preprocess(
# #             subset_str="kenya",
# #             regrid=regrid,
# #             regrid_method="nearest_s2d" if regrid else None,
# #         )
# #     else:
# #         raise ValueError(f"Unknown dataset name: {dataset_name}")

# #     print(f"Preprocessing completed for {dataset_name}. Output saved to: {output_path}")
# #     return output_path

# # if __name__ == "__main__":
# #     if not data_folder or not task:
# #         print("Usage: python run_pipeline.py <data_folder> <task: preprocess, engineer, ealstm, analysis> <dataset_name: optional> <regrid: optional>")
# #         sys.exit(1)

# #     if task == "preprocess":
# #         if not dataset_name:
# #             print("Please specify a dataset name for preprocessing.")
# #             sys.exit(1)
# #         preprocess(data_folder, dataset_name)
# #     else:
# #         print(f"Task '{task}' is not implemented yet.")

import argparse
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from src.preprocessor.utils import check_raw_files

from src.preprocessor import (
    CHIRPSPreprocessor,
    ERA5LandPreprocessor,
    ERA5LandSoilTypePreprocessor,
    MODISNDVIPreprocessor,
    SRTMPreprocessor,
    MODISLSTPreprocessor,
    MODISPETPreprocessor,
    SoilGridsPreprocessor,
    BasePreProcessor,
)

DATASETS = (
    "chirps",
    "modis_ndvi",
    "modis_lst",
    "modis_pet",
    "srtm",
    "era5_land",
    "era5_land_slt",
    "soilgrids",
)
REGRID_REQUIRED_DATASETS = {"modis_ndvi", "modis_pet"}

TASKS = ("preprocess", "engineer", "ealstm", "analysis")


def _available_cpus() -> int:
    """Return available CPU worker count across Linux/Colab and local OSes."""
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse and validate positional CLI arguments."""
    parser = argparse.ArgumentParser(
        usage="python run_pipeline.py <data_folder> <task> [dataset_name] [regrid]",
        description="Run preprocessing, feature engineering, EA-LSTM training, or analysis.",
    )
    parser.add_argument(
        "data_folder",
        type=Path,
        help="Root data directory containing raw/, GEE_Exports/, interim/, and features/.",
    )
    parser.add_argument(
        "task",
        choices=TASKS,
        help="Pipeline task to execute.",
    )
    parser.add_argument(
        "dataset_name",
        nargs="?",
        choices=DATASETS,
        default=None,
        help="Dataset name (required when task is 'preprocess').",
    )
    parser.add_argument(
        "regrid",
        nargs="?",
        type=Path,
        default=None,
        help="Optional path to reference NetCDF grid for spatial regridding.",
    )

    args = parser.parse_args(argv)

    if not args.data_folder.exists():
        parser.error(f"Data path does not exist: {args.data_folder}")

    if args.regrid is not None and not args.regrid.exists():
        parser.error(f"Regrid path does not exist: {args.regrid}")

    if args.task == "preprocess":
        if args.dataset_name is None:
            parser.error(
                f"Please specify a dataset name for preprocessing. Choose from: {', '.join(DATASETS)}"
            )
        if args.dataset_name in REGRID_REQUIRED_DATASETS and args.regrid is None:
            parser.error(
                f"A reference grid path (<regrid>) is required for '{args.dataset_name}'."
            )

    return args


def preprocess(
    data_folder: Path,
    dataset_name: str,
    regrid: Optional[Path] = None,
    subset_str: str = "kenya",
) -> Path:
    """Validate raw GEE exports and run dataset-specific preprocessing."""
    n_workers = 1 if regrid is not None else _available_cpus()

    registry: Dict[
        str,
        Tuple[Callable[[], BasePreProcessor], Callable[[BasePreProcessor], Path]],
    ] = {
        "chirps": (
            lambda: CHIRPSPreprocessor(data_folder=data_folder),
            lambda p: p.preprocess(
                subset_str=subset_str,
                regrid=regrid,
                regrid_method="bilinear" if regrid else None,
                n_processes=n_workers,
                cleanup=False,
            ),
        ),
        "modis_ndvi": (
            lambda: MODISNDVIPreprocessor(data_folder=data_folder),
            lambda p: p.preprocess(
                subset_str=subset_str,
                regrid=regrid,
                regrid_method="bilinear" if regrid else None,
                rolling_window=3,
                reference_period=("2002", "2019"),
                cleanup=False,
            ),
        ),
        "modis_lst": (
            lambda: MODISLSTPreprocessor(data_folder=data_folder),
            lambda p: p.preprocess(
                subset_str=subset_str,
                regrid=regrid,
                regrid_method="bilinear" if regrid else None,
                n_processes=1,
                cleanup=False,
            ),
        ),
        "modis_pet": (
            lambda: MODISPETPreprocessor(data_folder=data_folder),
            lambda p: p.preprocess(
                subset_str=subset_str,
                regrid=regrid,
                regrid_method="bilinear" if regrid else None,
                n_processes=1,
                cleanup=False,
            ),
        ),
        "srtm": (
            lambda: SRTMPreprocessor(data_folder=data_folder),
            lambda p: p.preprocess(
                subset_str=subset_str,
                regrid=regrid,
                regrid_method="bilinear" if regrid else None,
                clean_weights=False,
            ),
        ),
        "era5_land": (
            lambda: ERA5LandPreprocessor(data_folder=data_folder),
            lambda p: p.preprocess(
                subset_str=subset_str,
                regrid=regrid,
                regrid_method="bilinear" if regrid else None,
                n_processes=n_workers,
                cleanup=False,
            ),
        ),
        "era5_land_slt": (
            lambda: ERA5LandSoilTypePreprocessor(data_folder=data_folder),
            lambda p: p.preprocess(
                subset_str=subset_str,
                regrid=regrid,
                regrid_method="nearest_s2d" if regrid else None,
            ),
        ),
        "soilgrids": (
            lambda: SoilGridsPreprocessor(data_folder=data_folder),
            lambda p: p.preprocess(
                subset_str=subset_str,
                regrid=regrid,
                regrid_method="bilinear" if regrid else None,
            ),
        ),
    }

    if dataset_name not in registry:
        raise ValueError(f"Unknown dataset name: {dataset_name}")

    build_preprocessor, run_preprocessor = registry[dataset_name]
    preprocessor = build_preprocessor()

    check_raw_files(
        preprocessor.dataset,
        preprocessor.raw_folder / preprocessor.dataset,
        preprocessor.gee_exports / preprocessor.dataset,
    )

    output_path = run_preprocessor(preprocessor)
    print(f"Preprocessing completed for {dataset_name}. Output saved to: {output_path}")
    return output_path


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)

    if args.task == "preprocess":
        preprocess(
            data_folder=args.data_folder,
            dataset_name=args.dataset_name,
            regrid=args.regrid,
        )
    else:
        print(f"Task '{args.task}' is not implemented yet.")


if __name__ == "__main__":
    main()