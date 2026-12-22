from .dsgg.ocdsg_sgdet import build as build_sgdet
from .dsgg.ocdsg_pointer_sgdet import build as build_pointer_sgdet


def build_model(args):
    if getattr(args, "use_pointer_matching", False):
        return build_pointer_sgdet(args)
    return build_sgdet(args)
