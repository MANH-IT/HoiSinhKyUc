from pathlib import Path

import streamlit.components.v1 as components

_COMPONENT_DIR = Path(__file__).resolve().parent / "frontend"
_mask_editor = components.declare_component(
    "mask_editor",
    path=str(_COMPONENT_DIR),
)


def mask_editor(image, mask=None, brush_size=8, key=None):
    return _mask_editor(
        image=image,
        mask=mask,
        brush_size=int(brush_size),
        key=key,
        default=None,
    )
