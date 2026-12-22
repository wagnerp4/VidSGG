"""Canonical Action Genome taxonomy and constants (35 objects, 26 predicates)."""

from typing import Dict, List

AG_OBJECT_CLASSES: List[str] = [
    "__background__",
    "person",
    "bag",
    "bed",
    "blanket",
    "book",
    "box",
    "broom",
    "chair",
    "closet/cabinet",
    "clothes",
    "cup/glass/bottle",
    "dish",
    "door",
    "doorknob",
    "doorway",
    "floor",
    "food",
    "groceries",
    "laptop",
    "light",
    "medicine",
    "mirror",
    "paper/notebook",
    "phone/camera",
    "picture",
    "pillow",
    "refrigerator",
    "sandwich",
    "shelf",
    "shoe",
    "sofa/couch",
    "table",
    "television",
    "towel",
    "vacuum",
    "window",
]

AG_ATTENTION_PREDICATES: List[str] = [
    "looking_at",
    "not_looking_at",
    "unsure",
]

AG_SPATIAL_PREDICATES: List[str] = [
    "above",
    "beneath",
    "in_front_of",
    "behind",
    "on_the_side_of",
    "in",
]

AG_CONTACTING_PREDICATES: List[str] = [
    "carrying",
    "covered_by",
    "drinking_from",
    "eating",
    "have_it_on_the_back",
    "holding",
    "leaning_on",
    "lying_on",
    "not_contacting",
    "other_relationship",
    "sitting_on",
    "standing_on",
    "touching",
    "twisting",
    "wearing",
    "wiping",
    "writing_on",
]

AG_ALL_PREDICATES: List[str] = (
    AG_ATTENTION_PREDICATES + AG_SPATIAL_PREDICATES + AG_CONTACTING_PREDICATES
)

AG_PREDICATE_TO_IDX: Dict[str, int] = {p: i for i, p in enumerate(AG_ALL_PREDICATES)}
AG_OBJECT_TO_IDX: Dict[str, int] = {o: i for i, o in enumerate(AG_OBJECT_CLASSES)}

NUM_OBJECT_CLASSES = len(AG_OBJECT_CLASSES)  # 37 incl. __background__ (36 foreground incl. person)
NUM_ATTENTION_CLASSES = len(AG_ATTENTION_PREDICATES)  # 3
NUM_SPATIAL_CLASSES = len(AG_SPATIAL_PREDICATES)  # 6
NUM_CONTACTING_CLASSES = len(AG_CONTACTING_PREDICATES)  # 17
NUM_ALL_PREDICATES = len(AG_ALL_PREDICATES)  # 26
