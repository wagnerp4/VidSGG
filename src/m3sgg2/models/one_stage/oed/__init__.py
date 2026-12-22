from .dsgg_single_sgdet import build as build_single_sgdet
from .dsgg_single_xcls import build as build_single_xcls
from .dsgg_multi_sgdet import build as build_multi_sgdet
from .dsgg_multi_xcls import build as build_multi_xcls


def build_model(args):
    if args.dataset_file == "ag_single":
        return build_single_sgdet(args) if args.dsgg_task == "sgdet" else build_single_xcls(args)
    if args.dataset_file == "ag_multi":
        return build_multi_sgdet(args) if args.dsgg_task == "sgdet" else build_multi_xcls(args)
    raise ValueError(f"Unsupported OED dataset_file: {args.dataset_file}")
