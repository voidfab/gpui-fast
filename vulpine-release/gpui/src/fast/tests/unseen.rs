// Modified by Longbridge for gpui-fast.
//! Elements drawn in [`Window::without_a11y_or_focus`] are painted and are
//! nowhere else: no accessibility node, no place in the tab order, no text
//! input, whether they are built or drawn again from the last frame.

use std::{
    borrow::Cow,
    cell::Cell,
    panic::{AssertUnwindSafe, catch_unwind},
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use accesskit::Role;

use crate::{
    AnyElement, App, Bounds, Context, DevicePixels, Element, ElementId, Entity, FocusHandle, Font,
    FontId, FontMetrics, FontRun, GlobalElementId, GlyphId, InspectorElementId, IntoElement,
    LayoutId, LineLayout, NoopTextSystem, Pixels, PlatformTextSystem, Render, RenderGlyphParams,
    Result, Size, StyleRefinement, TestAppContext, TextRenderingMode, Window, WindowHandle,
    deferred, div, prelude::*, px,
};

/// The font size only the unseen text of [`Page`] has.
const UNSEEN_TEXT: Pixels = px(31.);

/// The no-op text system with glyphs that have pixels, counting those of
/// [`UNSEEN_TEXT`] drawn for the atlas.
#[derive(Default)]
struct CountingText {
    drawn: AtomicUsize,
}

impl PlatformTextSystem for CountingText {
    fn add_fonts(&self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        NoopTextSystem.add_fonts(fonts)
    }
    fn all_font_names(&self) -> Vec<String> {
        NoopTextSystem.all_font_names()
    }
    fn font_id(&self, font: &Font) -> Result<FontId> {
        NoopTextSystem.font_id(font)
    }
    fn font_metrics(&self, font: FontId) -> FontMetrics {
        NoopTextSystem.font_metrics(font)
    }
    fn typographic_bounds(&self, font: FontId, glyph: GlyphId) -> Result<Bounds<f32>> {
        NoopTextSystem.typographic_bounds(font, glyph)
    }
    fn advance(&self, font: FontId, glyph: GlyphId) -> Result<Size<f32>> {
        NoopTextSystem.advance(font, glyph)
    }
    fn glyph_for_char(&self, font: FontId, ch: char) -> Option<GlyphId> {
        NoopTextSystem.glyph_for_char(font, ch)
    }
    fn glyph_raster_bounds(&self, _: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
        let size = crate::size(DevicePixels(8), DevicePixels(8));
        Ok(Bounds::new(Default::default(), size))
    }
    fn rasterize_glyph(
        &self,
        params: &RenderGlyphParams,
        bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        if params.font_size == UNSEEN_TEXT {
            self.drawn.fetch_add(1, Ordering::Relaxed);
        }
        Ok((bounds.size, vec![255; 64]))
    }
    fn layout_line(&self, text: &str, size: Pixels, runs: &[FontRun]) -> LineLayout {
        NoopTextSystem.layout_line(text, size, runs)
    }
    fn recommended_rendering_mode(&self, font: FontId, size: Pixels) -> TextRenderingMode {
        NoopTextSystem.recommended_rendering_mode(font, size)
    }
}

/// How a [`Page`] draws the element between its two buttons.
#[derive(Clone, Copy, PartialEq)]
enum How {
    Seen,
    Unseen,
    /// After a call nested in the call has returned.
    Nested,
    /// Seen, after a call that unwound.
    Unwound,
    /// Seen, after a call nested in a call unwound out of both.
    UnwoundTwice,
}

/// Its child, prepainted and painted the way `how` says.
struct Drawn {
    how: How,
    child: AnyElement,
}

impl Drawn {
    fn draw(&mut self, window: &mut Window, draw: impl FnOnce(&mut AnyElement, &mut Window)) {
        let child = &mut self.child;
        let unwinds = |f: &mut dyn FnMut()| {
            assert!(catch_unwind(AssertUnwindSafe(f)).is_err(), "it unwinds");
        };
        match self.how {
            How::Seen => draw(child, window),
            How::Unseen => window.without_a11y_or_focus(|window| draw(child, window)),
            How::Nested => window.without_a11y_or_focus(|window| {
                window.without_a11y_or_focus(|_| ());
                draw(child, window);
            }),
            How::Unwound => {
                unwinds(&mut || {
                    window.without_a11y_or_focus(|_| std::panic::resume_unwind(Box::new(())))
                });
                draw(child, window);
            }
            How::UnwoundTwice => {
                unwinds(&mut || {
                    window.without_a11y_or_focus(|window| {
                        window.without_a11y_or_focus(|_| std::panic::resume_unwind(Box::new(())))
                    })
                });
                draw(child, window);
            }
        }
    }
}

impl Element for Drawn {
    type RequestLayoutState = ();
    type PrepaintState = ();

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, ()) {
        (self.child.request_layout(window, cx), ())
    }

    fn prepaint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        _: Bounds<Pixels>,
        (): &mut (),
        window: &mut Window,
        cx: &mut App,
    ) {
        self.draw(window, |child, window| {
            child.prepaint(window, cx);
        });
    }

    fn paint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        _: Bounds<Pixels>,
        (): &mut (),
        (): &mut (),
        window: &mut Window,
        cx: &mut App,
    ) {
        self.draw(window, |child, window| child.paint(window, cx));
    }
}

fn button(name: &'static str, focus: &FocusHandle) -> crate::Stateful<crate::Div> {
    div()
        .id(name)
        .role(Role::Button)
        .aria_label(name)
        .track_focus(focus)
        .on_a11y_action(accesskit::Action::Click, |_, _, _| {})
        .w(px(200.))
        .h(px(40.))
}

type Middle = Rc<dyn Fn(&FocusHandle) -> AnyElement>;

/// A button, what `middle` draws as `how` says, and a button.
struct Page {
    how: How,
    middle: Middle,
    /// Of the button before, the middle and the button after.
    focus: [FocusHandle; 3],
}

impl Render for Page {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let [before, middle, after] = &self.focus;
        div()
            .size_full()
            .child(button("before", before))
            .child(Drawn {
                how: self.how,
                child: (self.middle)(middle),
            })
            .child(button("after", after))
    }
}

fn open(
    cx: &mut TestAppContext,
    how: How,
    middle: impl Fn(&FocusHandle) -> AnyElement + 'static,
) -> WindowHandle<Page> {
    let window = cx.add_window(|_, cx| Page {
        how,
        middle: Rc::new(middle),
        focus: [(); 3].map(|()| cx.focus_handle().tab_stop(true)),
    });
    cx.update_window(window.into(), |_, window, _| {
        window.set_a11y_active_for_tests(true)
    })
    .unwrap();
    window
}

fn middle_button(focus: &FocusHandle) -> AnyElement {
    button("middle", focus)
        .text_size(UNSEEN_TEXT)
        .child("unseen")
        .into_any_element()
}

/// What anybody but the eye finds of a frame of the page.
#[derive(Debug, PartialEq)]
struct Found {
    /// The labels in the accessibility tree, if there is one.
    labels: Vec<String>,
    /// The page's focus handles in tab order.
    tabs: Vec<usize>,
    /// Those with a place in the key dispatch tree.
    places: Vec<usize>,
}

fn found(cx: &mut TestAppContext, handle: WindowHandle<Page>) -> Found {
    found_after(cx, handle, |_, _| ())
}

/// As [`found`], in the frame `act` asks for.
fn found_after(
    cx: &mut TestAppContext,
    handle: WindowHandle<Page>,
    act: impl FnOnce(&mut Window, &mut App),
) -> Found {
    let page = handle.root(cx).unwrap();
    cx.update_window(handle.into(), |_, window, cx| {
        act(window, cx);
        window.draw(cx).clear(cx);
        let focus = page.read(cx).focus.clone();
        let mut labels = Vec::new();
        if window.is_a11y_active() {
            // what can be dumped is what was sent
            let dump = window.debug_a11y_tree_json().expect("a tree");
            let tree = crate::fast::a11y::last_tree(window).expect("a tree");
            for (id, node) in &tree.nodes {
                let Some(label) = node.label() else { continue };
                if ["before", "middle", "after"].contains(&label) {
                    assert!(dump.contains(label));
                    assert!(window.a11y.action_listeners.contains_key(id));
                    assert!(window.a11y.focus_ids.contains_key(id));
                    labels.push(label.to_string());
                }
            }
            for name in ["before", "middle", "after"] {
                assert_eq!(
                    dump.contains(name),
                    labels.iter().any(|l| l == name),
                    "{name}"
                );
            }
            assert_eq!(window.a11y.action_listeners.len(), labels.len());
            assert_eq!(window.a11y.focus_ids.len(), labels.len());
        }
        let index = |handle: &FocusHandle| focus.iter().position(|f| f.id == handle.id).unwrap();
        let frame = &mut window.rendered_frame;
        let mut tabs = Vec::new();
        let mut at = None;
        while let Some(next) = frame.tab_stops.next(at.as_ref()) {
            let next = (index(&next), next.id);
            if tabs.contains(&next.0) {
                break;
            }
            tabs.push(next.0);
            at = Some(next.1);
        }
        let placed = |ix: &usize| {
            frame
                .dispatch_tree
                .focusable_node_id(focus[*ix].id)
                .is_some()
        };
        Found {
            labels,
            tabs,
            places: (0..3).filter(placed).collect(),
        }
    })
    .unwrap()
}

fn all() -> Found {
    Found {
        labels: ["before", "middle", "after"].map(String::from).to_vec(),
        tabs: vec![0, 1, 2],
        places: vec![0, 1, 2],
    }
}

fn outer() -> Found {
    Found {
        labels: ["before", "after"].map(String::from).to_vec(),
        tabs: vec![0, 2],
        places: vec![0, 2],
    }
}

/// A labelled button that can hold the focus is painted, its glyphs drawn
/// into the atlas, and is nowhere else; the buttons beside it are.
#[test]
fn an_unseen_button_is_only_painted() {
    for how in [How::Seen, How::Unseen] {
        let text = Arc::new(CountingText::default());
        let mut cx = TestAppContext::with_text_system(text.clone());
        let window = open(&mut cx, how, middle_button);
        let want = if how == How::Seen { all() } else { outer() };
        assert_eq!(found(&mut cx, window), want);
        assert!(
            text.drawn.load(Ordering::Relaxed) > 0,
            "its glyphs are drawn"
        );
        drop(window);
        cx.quit();
    }
}

/// A call nested in another ends without ending the other, and a call that
/// unwinds ends all the same.
#[crate::test]
fn nested_calls_and_calls_that_unwind_leave_the_window_as_it_was(cx: &mut TestAppContext) {
    let cases = [
        ("nested", How::Nested, outer()),
        ("unwound", How::Unwound, all()),
        ("unwound twice", How::UnwoundTwice, all()),
    ];
    for (what, how, want) in cases {
        let window = open(cx, how, middle_button);
        assert_eq!(found(cx, window), want, "{what}");
    }
}

/// The focus is not held by an element that is only painted, nor does text
/// typed go to it, though another element with the same handle holds both.
#[crate::test]
fn an_unseen_element_does_not_take_the_focus(cx: &mut TestAppContext) {
    for how in [How::Seen, How::Unseen] {
        let window = open(cx, how, |focus| {
            button("middle", focus)
                .child(super::retained::text_input(focus.clone(), "middle"))
                .into_any_element()
        });
        cx.update_window(window.into(), |page, window, cx| {
            let page = page.downcast::<Page>().unwrap();
            let focus = page.read(cx).focus.clone();
            window.focus(&focus[1], cx);
            window.draw(cx).clear(cx);
            let seen = how == How::Seen;
            assert_eq!(window.rendered_frame.focus, seen.then_some(focus[1].id));
            assert_eq!(window.a11y.nodes.focus.is_some(), seen);
            assert_eq!(window.platform_window.take_input_handler().is_some(), seen);
            if seen {
                return;
            }
            // the first button, painted first, has the middle's handle too
            page.update(cx, |page, cx| {
                page.focus[0] = page.focus[1].clone();
                cx.notify();
            });
            window.draw(cx).clear(cx);
            assert_eq!(window.rendered_frame.focus, Some(focus[1].id));
            let tree = crate::fast::a11y::last_tree(window).unwrap();
            let held = tree.nodes.iter().find(|(id, _)| *id == tree.focus);
            assert_eq!(held.unwrap().1.label(), Some("before"));
        })
        .unwrap();
    }
}

/// What an unseen element defers to the end of the frame is as unseen.
#[crate::test]
fn what_an_unseen_element_defers_is_unseen(cx: &mut TestAppContext) {
    for (how, want) in [(How::Seen, vec!["middle"]), (How::Unseen, vec![])] {
        let window = open(cx, how, |focus| {
            deferred(button("middle", focus)).into_any_element()
        });
        for _ in 0..2 {
            let found = found(cx, window);
            let middle = found.labels.iter().filter(|label| *label == "middle");
            assert_eq!(middle.collect::<Vec<_>>(), want);
            assert_eq!(found.tabs.contains(&1), how == How::Seen);
            assert_eq!(found.places.contains(&1), how == How::Seen);
        }
    }
}

/// A view that is a button.
struct Inner {
    focus: FocusHandle,
    builds: Rc<Cell<usize>>,
}

impl Render for Inner {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        self.builds.set(self.builds.get() + 1);
        button("middle", &self.focus)
    }
}

/// A view is not drawn again from a frame that saw it where it is unseen, nor
/// the other way round, and one notified on its own is built again as it was;
/// a frame that changes nothing still draws it again.
#[crate::test]
fn views_drawn_again_are_as_unseen_as_they_were(cx: &mut TestAppContext) {
    for (cached, a11y) in [(false, false), (false, true), (true, false), (true, true)] {
        let what = format!("cached {cached}, accessibility {a11y}");
        let builds = Rc::new(Cell::new(0));
        let inner: Entity<Inner> = cx.update(|cx| {
            let focus = cx.focus_handle().tab_stop(true);
            cx.new(|_| Inner {
                focus,
                builds: builds.clone(),
            })
        });
        let window = open(cx, How::Seen, {
            let inner = inner.clone();
            move |_| {
                let style = StyleRefinement::default().w(px(200.)).h(px(40.));
                if cached {
                    inner.clone().cached(style).into_any_element()
                } else {
                    inner.clone().into_any_element()
                }
            }
        });
        window
            .update(cx, |page, _, cx| {
                page.focus[1] = inner.read(cx).focus.clone();
            })
            .unwrap();
        cx.update_window(window.into(), |_, window, _| {
            window.set_a11y_active_for_tests(a11y)
        })
        .unwrap();
        let want = |how: How| {
            let mut want = if how == How::Seen { all() } else { outer() };
            if !a11y {
                want.labels.clear();
            }
            want
        };
        found(cx, window);
        for how in [How::Unseen, How::Seen, How::Unseen] {
            window
                .update(cx, |page, _, cx| {
                    page.how = how;
                    cx.notify();
                })
                .unwrap();
            assert_eq!(found(cx, window), want(how), "{what}: crossed over");
            let had = builds.get();
            window.update(cx, |_, _, cx| cx.notify()).unwrap();
            assert_eq!(found(cx, window), want(how), "{what}: drawn again");
            assert_eq!(builds.get(), had, "{what}: and not built");
            cx.update(|cx| inner.update(cx, |_, cx| cx.notify()));
            assert_eq!(found(cx, window), want(how), "{what}: built on its own");
            assert_eq!(builds.get(), had + 1, "{what}: built");
        }
    }
}

/// A view scrolling a button and rows under it.
struct Scroller {
    focus: FocusHandle,
    scroll: crate::ScrollHandle,
}

impl Render for Scroller {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .id("scroller")
            .overflow_y_scroll()
            .track_scroll(&self.scroll)
            .w(px(200.))
            .h(px(100.))
            .bg(crate::white())
            .child(button("middle", &self.focus))
            .children((0..40u32).map(|row| div().h(px(20.)).bg(crate::rgb(0x100000 + row * 0x10))))
    }
}

/// A scroll container is not drawn from a layer painted while it was seen
/// once it is unseen, nor the other way round. The view holding it is not
/// told of the change, so nothing else has the layer painted again.
#[crate::test]
fn a_layer_is_not_composited_from_seen_to_unseen(cx: &mut TestAppContext) {
    if !crate::fast::layers::COMPILED {
        return;
    }
    for a11y in [false, true] {
        for (from, to) in [(How::Seen, How::Unseen), (How::Unseen, How::Seen)] {
            let inner = cx.new(|cx| Scroller {
                focus: cx.focus_handle().tab_stop(true),
                scroll: crate::ScrollHandle::new(),
            });
            let window = open(cx, from, {
                let inner = inner.clone();
                move |_| inner.clone().into_any_element()
            });
            window
                .update(cx, |page, _, cx| {
                    page.focus[1] = inner.read(cx).focus.clone();
                })
                .unwrap();
            cx.update_window(window.into(), |_, window, _| {
                window.set_scroll_layers(true);
                window.set_a11y_active_for_tests(a11y)
            })
            .unwrap();
            found(cx, window);
            for how in [from, to] {
                window
                    .update(cx, |page, _, cx| {
                        page.how = how;
                        cx.notify();
                    })
                    .unwrap();
                let mut want = if how == How::Seen { all() } else { outer() };
                if !a11y {
                    want.labels.clear();
                }
                let before = composited(cx, window);
                for step in 0..8 {
                    let found = found_after(cx, window, |window, cx| {
                        let wheel = crate::ScrollEvent {
                            position: crate::point(px(50.), px(90.)),
                            delta: crate::ScrollDelta::Pixels(crate::point(px(0.), px(-3.))),
                            ..Default::default()
                        };
                        window.dispatch_event(crate::PlatformInput::Scroll(wheel), cx);
                    });
                    assert_eq!(found, want, "accessibility {a11y}, step {step}");
                }
                assert!(
                    composited(cx, window) > before,
                    "accessibility {a11y}: the container is drawn from its layer"
                );
            }
        }
    }
}

/// How many frames of the window drew a scroll container from a layer they
/// did not paint.
fn composited(cx: &mut TestAppContext, window: WindowHandle<Page>) -> u64 {
    cx.update_window(window.into(), |_, window, _| {
        let stats = window.layout_stats();
        stats.layer_frames_composited - stats.layer_frames_repainted
    })
    .unwrap()
}
