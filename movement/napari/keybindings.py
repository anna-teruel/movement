"""Keybindings for ``movement`` widgets."""

from napari.viewer import Viewer

from movement.napari.edit_timeline_widget import EditControlsWidget

START_FRAME_KEY = "X"
END_FRAME_KEY = "Shift-X"


def init_keybindings(
    viewer: Viewer, edit_controls: EditControlsWidget
) -> None:
    """Bind ``movement`` keyboard shortcuts to the given viewer.

    Called from ``MovementMetaWidget.__init__``, once a viewer exists.

    Parameters
    ----------
    viewer
        The napari viewer to bind the keys to.
    edit_controls
        The edit controls widget whose selected edit action's
        start/end frame will be set.

    """
    viewer.bind_key(
        START_FRAME_KEY,
        lambda v: _set_edit_action_frame(v, edit_controls, start_frame=True),
        overwrite=True,
    )
    viewer.bind_key(
        END_FRAME_KEY,
        lambda v: _set_edit_action_frame(v, edit_controls, start_frame=False),
        overwrite=True,
    )


def clear_keybindings(viewer: Viewer) -> None:
    """Remove ``movement`` keyboard shortcuts from the given viewer."""
    for key in (START_FRAME_KEY, END_FRAME_KEY):
        viewer.bind_key(key, None, overwrite=True)


def _set_edit_action_frame(
    viewer: Viewer,
    edit_controls: EditControlsWidget,
    start_frame: bool = True,
) -> None:
    """Set the selected edit action's start/end frame to the current frame.

    Aborts if there is no selected edit action or it has no associated
    ``movement`` points layer.
    """
    # Make sure an edit action is actually selected
    index = edit_controls.edit_action_stack.currentIndex()
    if index == 0:
        return
    container = edit_controls.valid_edit_actions[index - 1]
    # Terminate early if it isn't associated with a movement layer
    if container.movement_layer is None:
        return
    idx = str(viewer.dims.current_step[0])
    if start_frame:
        container.start_frame_textbox.setText(idx)
    else:
        container.end_frame_textbox.setText(idx)
