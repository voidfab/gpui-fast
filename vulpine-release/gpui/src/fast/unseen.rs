// Modified by Longbridge for gpui-fast.
//! Painting without being there: what [`Window::without_a11y_or_focus`]
//! prepaints and paints leaves pixels and nothing assistive technology or
//! the keyboard could reach.
//!
//! The call sets one flag, [`crate::window::a11y::A11y::fast_unseen`], and
//! tells the tab order being built. While it is set the window says
//! accessibility is not active, so no element builds a node, and the places
//! that register a focus handle — the dispatch tree, the tab order, the
//! platform's text input — leave it out. What is drawn apart from the element
//! it came from carries the flag along: a deferred element keeps it until the
//! end of the frame, and a view or a scroll layer kept from the last frame is
//! only drawn again where the flag is as it was
//! ([`crate::fast::retained::RetainedContext`]).

use crate::Window;

impl Window {
    /// Invoke the given function, under which elements are painted as they
    /// are but do not exist for assistive technology or the keyboard: they
    /// make no accessibility nodes, take no place in the tab order, and
    /// neither hold the focus nor receive text input, even if their focus
    /// handle is focused. [`Self::is_a11y_active`] is `false` under it.
    ///
    /// Use it for a picture of an interface rather than the interface, such as
    /// one leaving in a transition, or painted ahead to fill the glyph atlas.
    ///
    /// Like [`Self::with_content_mask`], it covers what the function draws:
    /// an element must be both prepainted and painted under it. Elements under
    /// it still react to the mouse; an empty content mask while they are
    /// prepainted leaves them out of that too.
    ///
    /// This method should only be called during element drawing.
    // vulpine (FOX9-f02b62d1)
    pub fn without_a11y_or_focus<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        with(self, true, f)
    }
}

/// Runs `f` with the window's flag set to `unseen`, and puts back what it was
/// even if `f` unwinds.
pub(crate) fn with<R>(window: &mut Window, unseen: bool, f: impl FnOnce(&mut Window) -> R) -> R {
    struct PutBack<'a> {
        window: &'a mut Window,
        was: bool,
    }
    impl Drop for PutBack<'_> {
        fn drop(&mut self) {
            set(self.window, self.was);
        }
    }

    window.invalidator.debug_assert_paint_or_prepaint();
    let was = set(window, unseen);
    let put_back = PutBack { window, was };
    f(&mut *put_back.window)
}

/// Whether what is drawn now is only painted.
#[inline]
pub(crate) fn is(window: &Window) -> bool {
    window.a11y.fast_unseen
}

/// Sets the window's flag to `unseen`, returning what it was.
pub(crate) fn set(window: &mut Window, unseen: bool) -> bool {
    window.next_frame.tab_stops.unseen = unseen;
    std::mem::replace(&mut window.a11y.fast_unseen, unseen)
}
