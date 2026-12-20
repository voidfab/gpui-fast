// Modified by Longbridge for gpui-fast.
//! A window drawn by its host on demand (no display link asks it for frames): it says when it needs a draw
//! (`Window::on_invalidate`, `Window::is_dirty`), and its focused text input can be driven with the window at hand from
//! inside an update (`Window::with_input_handler`), so a host that holds the OS keyboard forwards IME composition to it.

use std::{cell::RefCell, ops::Range, rc::Rc};

use crate::{
    AnyWindowHandle, App, AppContext as _, Bounds, Context, Entity, FocusHandle, InputHandler,
    IntoElement, ParentElement as _, Pixels, Point, Render, Styled as _, TestAppContext,
    UTF16Selection, Window, canvas, div,
};

struct Count {
    n: u32,
}

/// A root that shows a model's number (the model is read in render, never observed by the root).
struct Shows {
    count: Entity<Count>,
}

impl Render for Shows {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div().child(format!("{}", self.count.read(cx).n))
    }
}

fn bump(count: &Entity<Count>, cx: &mut App) {
    count.update(cx, |c, cx| {
        c.n += 1;
        cx.notify();
    });
}

/// The test app draws a dirty window when an update's effects are flushed (its frame loop); a host-drawn window has no
/// such loop, which is why it listens. So each change here is made, and the window read, inside one update.
#[gpui::test]
fn test_on_invalidate_tells_each_change_once_until_drawn(cx: &mut TestAppContext) {
    let count = cx.new(|_| Count { n: 0 });
    let window: AnyWindowHandle = cx
        .add_window({
            let count = count.clone();
            move |_, _| Shows { count }
        })
        .into();
    let told = Rc::new(RefCell::new(0u32));
    let subscription = cx
        .update_window(window, |_, window, _| {
            assert!(!window.is_dirty(), "drawn when it opened");
            let told = told.clone();
            window.on_invalidate(move || *told.borrow_mut() += 1)
        })
        .expect("the window");

    // a model the root reads (not observed by it) dirties the window, and the window says so once
    let dirty = cx.update(|cx| {
        bump(&count, cx);
        bump(&count, cx);
        cx.update_window(window, |_, window, _| window.is_dirty())
            .expect("the window")
    });
    assert!(dirty, "a notify of a model the window read dirties it");
    assert_eq!(*told.borrow(), 1, "two notifies before a draw: told once");

    // the update's end drew it; the next change is told again
    cx.update(|cx| bump(&count, cx));
    assert_eq!(*told.borrow(), 2, "a change after the draw: told again");

    // a refresh is a change too
    cx.update_window(window, |_, window, _| window.refresh())
        .expect("the window");
    assert_eq!(*told.borrow(), 3);

    drop(subscription);
    cx.update(|cx| bump(&count, cx));
    assert_eq!(*told.borrow(), 3, "dropped: not told");
}

/// What a text input was asked to do.
#[derive(Default)]
struct Typed {
    text: String,
    marked: Option<String>,
}

struct Field {
    typed: Rc<RefCell<Typed>>,
}

impl InputHandler for Field {
    fn selected_text_range(
        &mut self,
        _: bool,
        _: &mut Window,
        _: &mut App,
    ) -> Option<UTF16Selection> {
        let end = self.typed.borrow().text.encode_utf16().count();
        Some(UTF16Selection {
            range: end..end,
            reversed: false,
        })
    }

    fn marked_text_range(&mut self, _: &mut Window, _: &mut App) -> Option<Range<usize>> {
        let typed = self.typed.borrow();
        let marked = typed.marked.as_ref()?;
        let end = typed.text.encode_utf16().count();
        Some(end..end + marked.encode_utf16().count())
    }

    fn text_for_range(
        &mut self,
        _: Range<usize>,
        _: &mut Option<Range<usize>>,
        _: &mut Window,
        _: &mut App,
    ) -> Option<String> {
        Some(self.typed.borrow().text.clone())
    }

    fn replace_text_in_range(
        &mut self,
        _: Option<Range<usize>>,
        text: &str,
        _: &mut Window,
        _: &mut App,
    ) {
        let mut typed = self.typed.borrow_mut();
        typed.marked = None;
        typed.text.push_str(text);
    }

    fn replace_and_mark_text_in_range(
        &mut self,
        _: Option<Range<usize>>,
        text: &str,
        _: Option<Range<usize>>,
        _: &mut Window,
        _: &mut App,
    ) {
        self.typed.borrow_mut().marked = Some(text.to_string());
    }

    fn unmark_text(&mut self, _: &mut Window, _: &mut App) {
        let mut typed = self.typed.borrow_mut();
        if let Some(marked) = typed.marked.take() {
            typed.text.push_str(&marked);
        }
    }

    fn bounds_for_range(
        &mut self,
        _: Range<usize>,
        _: &mut Window,
        _: &mut App,
    ) -> Option<Bounds<Pixels>> {
        None
    }

    fn character_index_for_point(
        &mut self,
        _: Point<Pixels>,
        _: &mut Window,
        _: &mut App,
    ) -> Option<usize> {
        None
    }
}

/// A view whose one text input registers [`Field`] while focused.
struct FieldView {
    focus: FocusHandle,
    typed: Rc<RefCell<Typed>>,
}

impl Render for FieldView {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let (focus, typed) = (self.focus.clone(), self.typed.clone());
        div().size_full().child(
            canvas(
                |_, _, _| {},
                move |_, _, window, cx| {
                    window.handle_input(
                        &focus,
                        Field {
                            typed: typed.clone(),
                        },
                        cx,
                    );
                },
            )
            .size_full(),
        )
    }
}

#[gpui::test]
fn test_a_host_drives_the_focused_text_input_with_the_window_at_hand(cx: &mut TestAppContext) {
    let typed = Rc::new(RefCell::new(Typed::default()));
    let focus = cx.update(|cx| cx.focus_handle());
    let window: AnyWindowHandle = cx
        .add_window({
            let (typed, focus) = (typed.clone(), focus.clone());
            move |_, _| FieldView { focus, typed }
        })
        .into();
    cx.update_window(window, |_, window, cx| {
        assert!(
            window.with_input_handler(cx, |_, _, _| ()).is_none(),
            "no text input focused: no handler"
        );
        window.focus(&focus, cx);
    })
    .expect("the window");

    // inside an update of the window (as a host's own input handler is called inside the host's), the IME's calls
    // reach the focused input with the window at hand
    let marked = cx
        .update_window(window, |_, window, cx| {
            window.with_input_handler(cx, |handler, window, cx| {
                handler.replace_and_mark_text_in_range(None, "ふ", None, window, cx);
                let first = handler.marked_text_range(window, cx);
                handler.replace_and_mark_text_in_range(None, "ふぉ", None, window, cx);
                handler.replace_text_in_range(None, "フォックス", window, cx);
                first
            })
        })
        .expect("the window");
    assert_eq!(marked, Some(Some(0..1)), "composing in place");
    assert_eq!(typed.borrow().text, "フォックス");
    assert_eq!(typed.borrow().marked, None);

    // the handler stays the window's: drawn again, still reached
    cx.update_window(window, |_, window, cx| {
        window.refresh();
        window.draw(cx).clear(cx);
        window.with_input_handler(cx, |handler, window, cx| {
            handler.replace_text_in_range(None, "!", window, cx)
        })
    })
    .expect("the window")
    .expect("the handler after the next draw");
    assert_eq!(typed.borrow().text, "フォックス!");
}
