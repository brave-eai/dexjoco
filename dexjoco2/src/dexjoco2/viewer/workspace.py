"""Session-only teleop layout. Each preview remains an independent Kit window."""
import asyncio
import logging

LOG = logging.getLogger(__name__)


def hide_simulation_settings():
    """Hide the PhysX UI without changing simulation/output/reset settings."""
    import carb.settings
    from omni.physx.bindings import _physx
    settings = carb.settings.get_settings()
    settings.set_bool(_physx.SETTING_AUTO_POPUP_SIMULATION_OUTPUT_WINDOW, False)
    settings.set_bool(_physx.SETTING_DISPLAY_SIMULATION_OUTPUT, False)


class CollectionWorkspace:
    MENU = 'Collection Workspace'
    ACTIONS = 'dexjoco2.collection_workspace'

    def __init__(self, controls, *, wrist=None, tactile=None):
        import omni.kit.actions.core
        import omni.kit.menu.utils as menus
        # Keep the panel's requested width when docking or restoring the layout.
        self._controls_width = controls.width
        self.windows = {name: window for name, window in
                        (('Controls', controls), ('Camera previews', wrist), ('Fingertip TacMaps', tactile))
                        if window is not None}
        self._layout_task = None
        self._closed = False
        self._actions = omni.kit.actions.core.get_action_registry()
        self._menu = []
        for name in self.windows:
            self._actions.register_action(self.ACTIONS, name, lambda name=name: self.show(name))
            self._menu.append(menus.MenuItemDescription(name=f'Show {name}', onclick_action=(self.ACTIONS, name)))
        self._actions.register_action(self.ACTIONS, 'restore', self.restore_layout)
        self._menu.append(menus.MenuItemDescription(name='Restore default layout',
                                                   onclick_action=(self.ACTIONS, 'restore')))
        menus.add_menu_items(self._menu, self.MENU)
        self.restore_layout()

    def show(self, name):
        """Reopen just this window, preserving other windows and their layout."""
        window = self.windows[name]
        window.visible = True
        window.focus()

    def restore_layout(self):
        if self._closed:
            return
        if self._layout_task is not None:
            self._layout_task.cancel()
        self._layout_task = asyncio.ensure_future(self._dock())

    async def _dock(self):
        import omni.kit.app
        import omni.ui as ui
        from omni.kit.viewport.utility import get_active_viewport_window
        app = omni.kit.app.get_app()
        try:
            # Kit must register windows before docking; never advance physics
            # or call app.update() recursively from a UI callback.
            for _ in range(60):
                await app.next_update_async()
                viewport_window = get_active_viewport_window()
                # The viewport utility returns a weakproxy; the native docking
                # binding requires a concrete WindowHandle instead.
                viewport = ui.Workspace.get_window(viewport_window.title) if viewport_window is not None else None
                if viewport is not None and all(ui.Workspace.get_window(w.title) for w in self.windows.values()):
                    break
            else:
                LOG.warning('Collection layout: viewport not ready; use Collection Workspace > Restore default layout')
                return
            hide_simulation_settings()
            # Editing panes remain available from Kit's Window menu. Hide them
            # only when applying the preset, not while the user is working.
            for title in ('Stage', 'Property', 'Layer', 'Render Settings', 'Semantics Schema Editor',
                          'Content', 'Content Browser', 'Console'):
                window = ui.Workspace.get_window(title)
                if window is not None and window.visible:
                    ui.Workspace.show_window(title, False)
            viewport_window.visible = True
            for window in self.windows.values():
                window.visible = True
                window.undock()
            await app.next_update_async()
            await app.next_update_async()
            controls = self.windows['Controls']
            width = max(viewport.width, 1)
            controls.dock_in(viewport, ui.DockPosition.RIGHT, min(.4, max(.2, self._controls_width / width)))
            await app.next_update_async()
            wrist = self.windows.get('Camera previews')
            tactile = self.windows.get('Fingertip TacMaps')
            bottom = wrist if wrist is not None else tactile
            if bottom is not None:
                height = max(viewport.height, 1)
                bottom.dock_in(viewport, ui.DockPosition.BOTTOM, min(.45, max(.25, 280 / height)))
                await app.next_update_async()
                if wrist is not None and tactile is not None:
                    tactile.dock_in(wrist, ui.DockPosition.RIGHT, .44)
            await app.next_update_async()
            for window in self.windows.values():
                window.focus()
            viewport.focus()
        except asyncio.CancelledError:
            raise
        except Exception:
            LOG.exception('Could not apply collection layout; panels remain available in Collection Workspace')

    def close(self):
        import omni.kit.menu.utils as menus
        self._closed = True
        if self._layout_task is not None:
            self._layout_task.cancel()
            self._layout_task = None
        menus.remove_menu_items(self._menu, self.MENU)
        self._actions.deregister_all_actions_for_extension(self.ACTIONS)
        self.windows.clear()
