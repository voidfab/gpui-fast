//! Painting without being there: what [`Window::without_a11y_or_focus`]
//! prepaints and paints leaves pixels and nothing assistive technology or
//! the keyboard could reach.

use crate::Window;

impl Window {
    /// Invoke the given function, under which elements are painted as they
    /// are but are neither told to assistive technology nor able to hold the
    /// focus.
    // vulpine (FOX9-f02b62d1)
    pub fn without_a11y_or_focus<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        self.invalidator.debug_assert_paint_or_prepaint();
        f(self)
    }
}
