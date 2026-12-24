crate::tl_file!("scene" ttl);

mod ending;
pub use ending::{EndingScene, RecordUpdateState};

pub mod game;
pub use game::{GameMode, GameScene, SimpleRecord};

mod loading;
pub use loading::{BasicPlayer, LoadingScene, UpdateFn, UploadFn};

use crate::{
    ext::{draw_image, screen_aspect, LocalTask, SafeTexture, ScaleType},
    judge::Judge,
    time::TimeManager,
    ui::{BillBoard, Dialog, Message, MessageHandle, MessageKind, TextPainter, Ui},
};
use anyhow::{Context, Error, Result};
use cfg_if::cfg_if;
use macroquad::prelude::*;
use std::{any::Any, cell::RefCell, sync::Mutex};
use tracing::warn;

#[derive(Default)]
pub enum NextScene {
    #[default]
    None,
    Pop,
    PopN(usize),
    PopWithResult(Box<dyn Any>),
    PopNWithResult(usize, Box<dyn Any>),
    Exit,
    Overlay(Box<dyn Scene>),
    Replace(Box<dyn Scene>),
}

thread_local! {
    pub static BILLBOARD: RefCell<(BillBoard, TimeManager)> = RefCell::new((BillBoard::new(), TimeManager::default()));
    pub static DIALOG: RefCell<Option<Dialog>> = RefCell::new(None);
}

/// Release thread-local texture owners while the renderer's GPU is still alive.
/// Android pthread-key destructors do not guarantee reverse initialization order.
pub fn clear_thread_resources() {
    DIALOG.with(|dialog| { dialog.borrow_mut().take(); });
    BILLBOARD.with(|board| {
        *board.borrow_mut() = (BillBoard::new(), TimeManager::default());
    });
    crate::ext::clear_black_texture();
    crate::core::clear_block_effect();
    crate::core::clear_judgment_zone();
}

#[inline]
pub fn show_error(error: Error) {
    warn!("show error: {error:?}");
    Dialog::error(error).show();
}

pub struct MessageBuilder {
    content: String,
    kind: MessageKind,
    duration: f32,
}

impl MessageBuilder {
    pub fn new(content: String) -> Self {
        Self {
            content,
            kind: MessageKind::Info,
            duration: 2.,
        }
    }

    #[inline]
    pub fn kind(mut self, kind: MessageKind) -> Self {
        self.kind = kind;
        self
    }

    #[inline]
    pub fn duration(mut self, t: f32) -> Self {
        self.duration = t;
        self
    }

    #[inline]
    pub fn ok(self) -> Self {
        self.kind(MessageKind::Ok)
    }

    #[inline]
    pub fn warn(self) -> Self {
        self.kind(MessageKind::Warn)
    }

    #[inline]
    pub fn error(self) -> Self {
        self.kind(MessageKind::Error)
    }

    fn show(&mut self) -> MessageHandle {
        BILLBOARD.with(|it| {
            let mut guard = it.borrow_mut();
            let (msg, handle) = Message::new(std::mem::take(&mut self.content), guard.1.now() as _, self.duration, self.kind.clone());
            guard.0.add(msg);
            handle
        })
    }

    #[inline]
    pub fn handle(mut self) -> MessageHandle {
        let handle = self.show();
        std::mem::forget(self);
        handle
    }
}

impl Drop for MessageBuilder {
    fn drop(&mut self) {
        self.show();
    }
}

#[inline]
pub fn show_message(msg: impl Into<String>) -> MessageBuilder {
    MessageBuilder::new(msg.into())
}

pub static INPUT_TEXT: Mutex<(Option<String>, Option<String>)> = Mutex::new((None, None));
#[cfg(not(target_arch = "wasm32"))]
pub static CHOSEN_FILE: Mutex<(Option<String>, Option<String>)> = Mutex::new((None, None));

#[inline]
pub fn request_input(id: impl Into<String>, text: &str) {
    request_input_full(id, text, false);
}
#[inline]
pub fn request_password(id: impl Into<String>, text: &str) {
    request_input_full(id, text, true);
}
pub fn request_input_full(id: impl Into<String>, #[allow(unused_variables)] text: &str, #[allow(unused_variables)] is_password: bool) {
    *INPUT_TEXT.lock().unwrap() = (Some(id.into()), None);
    cfg_if! {
        if #[cfg(target_os = "android")] {
            unsafe {
                let env = miniquad::native::attach_jni_env();
                let ctx = ndk_context::android_context().context();
                let class = (**env).GetObjectClass.unwrap()(env, ctx);
                let method = (**env).GetMethodID.unwrap()(env, class, b"inputText\0".as_ptr() as _, b"(Ljava/lang/String;)V\0".as_ptr() as _);
                let text = std::ffi::CString::new(text.to_owned()).unwrap();
                (**env).CallVoidMethod.unwrap()(env, ctx, method, (**env).NewStringUTF.unwrap()(env, text.as_ptr()));
            }
        } else if #[cfg(target_os = "ios")] {
            unsafe {
                use crate::objc::*;
                let view_ctrl = *miniquad::native::ios::VIEW_CTRL_OBJ.lock().unwrap();

                let alert: ObjcId = msg_send![
                    class!(UIAlertController),
                    alertControllerWithTitle: str_to_ns(ttl!("input"))
                    message: str_to_ns(ttl!("input-msg"))
                    preferredStyle: 1
                ];

                let action: ObjcId = msg_send![
                    class!(UIAlertAction),
                    actionWithTitle: str_to_ns("Cancel")
                    style: 1
                    handler: 0
                ];
                let _: () = msg_send![alert, addAction: action];
                let action: ObjcId = msg_send![
                    class!(UIAlertAction),
                    actionWithTitle: str_to_ns("OK")
                    style: 0
                    handler: ConcreteBlock::new({
                        let alert = alert; // TODO strong ptr?
                        move |_: ObjcId| {
                            let fields: ObjcId = msg_send![alert, textFields];
                            let field: ObjcId = msg_send![fields, firstObject];
                            let text: *const NSString = msg_send![field, text];
                            INPUT_TEXT.lock().unwrap().1 = Some((*text).as_str().to_owned());
                        }
                    }).copy()
                ];
                let _: () = msg_send![alert, addAction: action];

                let text = text.to_owned();
                let _: () = msg_send![alert, addTextFieldWithConfigurationHandler: ConcreteBlock::new(move |field: ObjcId| {
                    let _: () = msg_send![field, setPlaceholder: str_to_ns(ttl!("input-hint"))];
                    let _: () = msg_send![field, setText: str_to_ns(&text)];
                    if is_password {
                        let _: () = msg_send![field, setSecureTextEntry: runtime::YES];
                    }
                }).copy()];

                let _: () = msg_send![
                    view_ctrl as ObjcId,
                    presentViewController: alert
                    animated: runtime::YES
                    completion: 0 as ObjcId
                ];
            }
        } else {
            INPUT_TEXT.lock().unwrap().1 = Some(unsafe { get_internal_gl() }.quad_context.clipboard_get().unwrap_or_default());
            show_message(ttl!("pasted")).ok();
        }
    }
}

pub fn take_input() -> Option<(String, String)> {
    let mut w = INPUT_TEXT.lock().unwrap();
    w.0.clone().zip(std::mem::take(&mut w.1))
}

pub fn return_input(id: String, text: String) {
    *INPUT_TEXT.lock().unwrap() = (Some(id), Some(text));
}

#[cfg(not(target_arch = "wasm32"))]
pub fn request_file(id: impl Into<String>) {
    *CHOSEN_FILE.lock().unwrap() = (Some(id.into()), None);
    cfg_if! {
        if #[cfg(target_os = "android")] {
            unsafe {
                let env = miniquad::native::attach_jni_env();
                let ctx = ndk_context::android_context().context();
                let class = (**env).GetObjectClass.unwrap()(env, ctx);
                let method = (**env).GetMethodID.unwrap()(env, class, b"chooseFile\0".as_ptr() as _, b"()V\0".as_ptr() as _);
                (**env).CallVoidMethod.unwrap()(env, ctx, method);
            }
        } else if #[cfg(target_os = "ios")] {
            use once_cell::sync::Lazy;
            unsafe {
                use crate::objc::*;
                static PICKER_DELEGATE: Lazy<u64> = Lazy::new(|| unsafe {
                    let mut decl = ClassDecl::new("PickerDelegate", class!(NSObject)).unwrap();
                    extern "C" fn document_picker(_: &Object, _: Sel, _: ObjcId, documents: ObjcId) {
                        unsafe {
                            let url: ObjcId = msg_send![documents, firstObject];
                            let need_close: bool = msg_send![url, startAccessingSecurityScopedResource];
                            let mut error: ObjcId = std::ptr::null_mut();
                            let data: ObjcId = msg_send![class!(NSData), dataWithContentsOfURL: url options: 2 error: &mut error as *mut ObjcId];
                            if need_close {
                                let _: () = msg_send![url, stopAccessingSecurityScopedResource];
                            }
                            if data.is_null() {
                                show_message(ttl!("read-file-failed")).error();
                                if !error.is_null() {
                                    let msg: *const NSString = msg_send![error, localizedDescription];
                                    show_error(Error::msg((*msg).as_str()).context(ttl!("read-file-failed")));
                                }
                            } else {
                                extern "C" {
                                    #[allow(improper_ctypes)]
                                    pub fn NSTemporaryDirectory() -> *mut NSString;
                                }
                                let dir = NSTemporaryDirectory();
                                let uuid: ObjcId = msg_send![class!(NSUUID), UUID];
                                let uuid: *mut NSString = msg_send![uuid, UUIDString];
                                let path = format!("{}{}", (*dir).as_str(), (*uuid).as_str());
                                let _: () = msg_send![data, writeToFile: str_to_ns(&path) atomically: YES];
                                CHOSEN_FILE.lock().unwrap().1 = Some(path);
                            }
                        }
                    }
                    decl.add_method(sel!(documentPicker: didPickDocumentsAtURLs:), document_picker as extern "C" fn(&Object, Sel, ObjcId, ObjcId));
                    decl.register() as *const _ as _
                });

                let picker: ObjcId = msg_send![class!(UIDocumentPickerViewController), alloc];
                let picker: ObjcId = if available("14.0.0") {
                    let tp_cls = class!(UTType);
                    let ext = |e: &str| {
                        let tp: ObjcId = msg_send![tp_cls, typeWithFilenameExtension: str_to_ns(e)];
                        std::mem::transmute::<_, ShareId<NSObject>>(ShareId::from_ptr(tp))
                    };
                    let types = NSArray::from_slice(&[ext("zip"), ext("pez"), ext("jpg"), ext("png"), ext("jpeg"), ext("json"), ext("mp3"), ext("ogg")]);
                    let types: ObjcId = std::mem::transmute(types);
                    msg_send![picker, initForOpeningContentTypes: types]
                } else {
                    let ext = |e: &str| str_to_ns(e);
                    let types = NSArray::from_vec(vec![ext("public.image"), ext("public.archive")]);
                    let types: ObjcId = std::mem::transmute(types);
                    msg_send![picker, initWithDocumentTypes: types inMode: 0]
                };
                let dlg_obj: ObjcId = msg_send![*PICKER_DELEGATE as ObjcId, alloc];
                let dlg_obj: ObjcId = msg_send![dlg_obj, init];
                let _: () = msg_send![picker, setDelegate: dlg_obj];

                let view_ctrl = *miniquad::native::ios::VIEW_CTRL_OBJ.lock().unwrap();
                let _: () = msg_send![
                    view_ctrl as ObjcId,
                    presentViewController: picker
                    animated: runtime::YES
                    completion: 0 as ObjcId
                ];
            }
        } else { // desktop
            CHOSEN_FILE.lock().unwrap().1 = rfd::FileDialog::new().pick_file().map(|it| it.display().to_string());
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn take_file() -> Option<(String, String)> {
    let mut w = CHOSEN_FILE.lock().unwrap();
    w.0.clone().zip(std::mem::take(&mut w.1))
}

#[cfg(not(target_arch = "wasm32"))]
pub fn return_file(id: String, file: String) {
    *CHOSEN_FILE.lock().unwrap() = (Some(id), Some(file));
}

pub trait Scene {
    /// Current note-judgement time, after the scene has applied chart offset
    /// and playback speed. Export overlays must share this clock.
    fn chart_time(&self) -> Option<f32> {
        None
    }
    fn enter(&mut self, _tm: &mut TimeManager, _target: Option<RenderTarget>) -> Result<()> {
        Ok(())
    }
    fn pause(&mut self, _tm: &mut TimeManager) -> Result<()> {
        Ok(())
    }
    fn resume(&mut self, _tm: &mut TimeManager) -> Result<()> {
        Ok(())
    }
    fn on_result(&mut self, _tm: &mut TimeManager, _result: Box<dyn Any>) -> Result<()> {
        Ok(())
    }
    fn touch(&mut self, _tm: &mut TimeManager, _touch: &Touch) -> Result<bool> {
        Ok(false)
    }
    fn update(&mut self, tm: &mut TimeManager) -> Result<()>;
    /// `target` is resolved by the render target chooser for **this** frame.
    /// The video exporter rotates its offscreen targets every frame, so a scene
    /// must render into the target it is handed here rather than the one it was
    /// entered with.
    fn render(
        &mut self,
        tm: &mut TimeManager,
        ui: &mut Ui,
        target: Option<RenderTarget>,
    ) -> Result<()>;
    fn next_scene(&mut self, _tm: &mut TimeManager) -> NextScene {
        NextScene::None
    }
}

pub trait RenderTargetChooser {
    fn choose(&mut self) -> Option<RenderTarget>;
}
impl RenderTargetChooser for Option<RenderTarget> {
    fn choose(&mut self) -> Option<RenderTarget> {
        *self
    }
}
impl<F: FnMut() -> Option<RenderTarget>> RenderTargetChooser for F {
    fn choose(&mut self) -> Option<RenderTarget> {
        self()
    }
}

pub struct Main {
    pub scenes: Vec<Box<dyn Scene>>,
    times: Vec<f64>,
    target_chooser: Box<dyn RenderTargetChooser>,
    tm: TimeManager,
    paused: bool,
    last_update_time: f64,
    should_exit: bool,
    pub top_level: bool,
    touches: Option<Vec<Touch>>,
    pub viewport: Option<(i32, i32, i32, i32)>,
}

impl Main {
    pub async fn new(mut scene: Box<dyn Scene>, mut tm: TimeManager, mut target_chooser: impl RenderTargetChooser + 'static) -> Result<Self> {
        Judge::reset_input_subscriber();
        simulate_mouse_with_touch(false);
        scene.enter(&mut tm, target_chooser.choose())?;
        let last_update_time = tm.now();
        macro_rules! load_tex {
            ($path:literal) => {
                SafeTexture::from(Texture2D::from_image(&load_image($path).await?))
            };
        }
        let icons = [load_tex!("info.png"), load_tex!("warn.png"), load_tex!("ok.png"), load_tex!("error.png")];
        BILLBOARD.with(|it| it.borrow_mut().0.set_icons(icons));
        Ok(Self {
            scenes: vec![scene],
            times: Vec::new(),
            target_chooser: Box::new(target_chooser),
            tm,
            paused: false,
            last_update_time,
            should_exit: false,
            top_level: true,
            touches: None,
            viewport: None,
        })
    }

    pub fn update(&mut self) -> Result<()> {
        self.update_with_mutate(|_| {})
    }

    pub fn update_with_mutate(&mut self, f: impl Fn(&mut Touch)) -> Result<()> {
        if self.paused {
            return Ok(());
        }
        match self.scenes.last_mut().unwrap().next_scene(&mut self.tm) {
            NextScene::None => {}
            NextScene::Pop => {
                self.scenes.pop();
                self.tm.seek_to(self.times.pop().unwrap());
                self.scenes.last_mut().unwrap().enter(&mut self.tm, self.target_chooser.choose())?;
            }
            NextScene::PopN(num) => {
                for _ in 0..num {
                    self.scenes.pop();
                    self.tm.seek_to(self.times.pop().unwrap());
                }
                self.scenes.last_mut().unwrap().enter(&mut self.tm, self.target_chooser.choose())?;
            }
            NextScene::PopWithResult(result) => {
                self.scenes.pop();
                self.tm.seek_to(self.times.pop().unwrap());
                self.scenes.last_mut().unwrap().on_result(&mut self.tm, result)?;
                self.scenes.last_mut().unwrap().enter(&mut self.tm, self.target_chooser.choose())?;
            }
            NextScene::PopNWithResult(num, result) => {
                for _ in 0..num {
                    self.scenes.pop();
                    self.tm.seek_to(self.times.pop().unwrap());
                }
                self.scenes.last_mut().unwrap().on_result(&mut self.tm, result)?;
                self.scenes.last_mut().unwrap().enter(&mut self.tm, self.target_chooser.choose())?;
            }
            NextScene::Exit => {
                self.should_exit = true;
            }
            NextScene::Overlay(mut scene) => {
                self.times.push(self.tm.now());
                scene.enter(&mut self.tm, self.target_chooser.choose())?;
                self.scenes.push(scene);
            }
            NextScene::Replace(mut scene) => {
                scene.enter(&mut self.tm, self.target_chooser.choose())?;
                *self.scenes.last_mut().unwrap() = scene;
            }
        }
        Judge::on_new_frame();
        let mut touches = Judge::get_touches();
        touches.iter_mut().for_each(f);
        if !touches.is_empty() {
            let now = self.tm.now();
            let delta = (now - self.last_update_time) / touches.len() as f64;
            let start_time = self.tm.start_time;
            let mut last_err = None;
            DIALOG.with(|it| -> Result<()> {
                let mut index = 1;
                touches.retain_mut(|touch| {
                    let t = self.last_update_time + (index + 1) as f64 * delta;
                    index += 1;
                    let mut guard = it.borrow_mut();
                    if let Some(dialog) = guard.as_mut() {
                        if !dialog.touch(touch, t as _) {
                            drop(guard);
                            *it.borrow_mut() = None;
                        }
                        false
                    } else {
                        drop(guard);
                        self.tm.seek_to(t);
                        match self.scenes.last_mut().unwrap().touch(&mut self.tm, touch) {
                            Ok(val) => !val,
                            Err(err) => {
                                warn!("failed to handle touch: {:?}", err);
                                last_err = Some(err);
                                false
                            }
                        }
                    }
                });
                Ok(())
            })?;
            if let Some(err) = last_err {
                return Err(err);
            }
            self.tm.start_time = start_time;
        }
        self.touches = Some(touches);
        self.last_update_time = self.tm.now();
        DIALOG.with(|it| {
            if let Some(dialog) = it.borrow_mut().as_mut() {
                dialog.update(self.last_update_time as _);
            }
        });
        self.scenes.last_mut().unwrap().update(&mut self.tm)?;
        Ok(())
    }

    pub fn render(&mut self, painter: &mut TextPainter) -> Result<()> {
        self.render_with_overlay_target(painter, None)
    }

    /// Draw top-level messages and dialogs into a separate SDR target for display compositing.
    pub fn render_with_overlay_target(&mut self, painter: &mut TextPainter, overlay: Option<RenderTarget>) -> Result<()> {
        if self.paused {
            return Ok(());
        }
        // Ask for the target on every frame: an exporter may rotate its
        // offscreen targets, and a scene must not keep drawing into the one it
        // happened to be entered with.
        let target = self.target_chooser.choose();
        let mut ui = Ui::new(painter, self.viewport);
        ui.set_touches(self.touches.take().unwrap());
        ui.scope(|ui| self.scenes.last_mut().unwrap().render(&mut self.tm, ui, target))?;
        if self.top_level {
            push_camera_state();
            let mut overlay_camera = ui.camera();
            overlay_camera.render_target = overlay;
            set_camera(&overlay_camera);
            let mut gl = unsafe { get_internal_gl() };
            gl.flush();
            if overlay.is_some() {
                clear_background(BLANK);
            }
            // gl.quad_gl.render_pass(None);
            // gl.quad_gl.viewport(None);
            BILLBOARD.with(|it| {
                let mut guard = it.borrow_mut();
                let t = guard.1.now() as f32;
                guard.0.render(&mut ui, t);
            });
            DIALOG.with(|it| {
                if let Some(dialog) = it.borrow_mut().as_mut() {
                    dialog.render(&mut ui, self.tm.now() as _);
                }
            });
            pop_camera_state();
        }
        Ok(())
    }

    pub fn pause(&mut self) -> Result<()> {
        self.paused = true;
        self.scenes.last_mut().unwrap().pause(&mut self.tm)
    }

    pub fn resume(&mut self) -> Result<()> {
        self.paused = false;
        self.scenes.last_mut().unwrap().resume(&mut self.tm)
    }

    pub fn should_exit(&self) -> bool {
        self.should_exit
    }
}

fn draw_background(tex: Texture2D) {
    let asp = screen_aspect();
    let top = 1. / asp;
    draw_image(tex, Rect::new(-1., -top, 2., top * 2.), ScaleType::CropCenter);
    draw_rectangle(-1., -top, 2., top * 2., Color::new(0., 0., 0., 0.3));
}

pub(crate) struct SceneBackground {
    video: Option<crate::core::Video>,
    mode: crate::config::BackgroundVideoPlayback,
    interval: Option<(f64, f64)>,
    start: Option<f64>,
    preview_span: Option<f64>,
    transparent: bool,
    color: Option<Color>,
}

impl SceneBackground {
    pub(crate) fn new(config: &crate::config::Config) -> Result<Self> {
        let video = if config.background_mode == "video" {
            let path = config.background_video.as_ref().context("background video path is required")?;
            Some(crate::core::Video::open_background(path.into()).context("failed to open background video")?)
        } else {
            None
        };
        let color = match config.background_mode.as_str() {
            "solid" => {
                let [r, g, b, a] = config.background_color;
                Some(Color::new(r, g, b, a))
            }
            "video" | "none" => Some(if config.transparent_background { BLANK } else { BLACK }),
            _ => None,
        };
        Ok(Self {
            video,
            mode: config.background_video_playback,
            interval: config.background_video_interval,
            start: None,
            preview_span: None,
            transparent: config.transparent_background,
            color,
        })
    }

    pub(crate) fn set_preview_span(&mut self, span: f64) {
        self.preview_span = Some(span);
    }

    pub(crate) fn draw(&mut self, image: Texture2D, aspect: f32, now: f64) -> Result<bool> {
        use crate::config::BackgroundVideoPlayback::{Repeat, Stretch};
        let Some(color) = self.color else {
            clear_background(BLACK);
            draw_background(image);
            return Ok(true);
        };
        clear_background(color);
        let Some(video) = self.video.as_mut() else {
            return Ok(color.a != 0.);
        };
        let start = *self.start.get_or_insert(now);
        let (start, span) = self.interval.unwrap_or((start, self.preview_span.unwrap_or(1.)));
        let elapsed = (now - start).max(0.);
        let source_time = if matches!(self.mode, Stretch) {
            let duration = video.duration().context("The video duration is unavailable for stretch playback")?;
            (elapsed / span.max(f64::EPSILON)).clamp(0., 1. - f64::EPSILON) * duration
        } else {
            elapsed
        };
        let visible = video.update_background(source_time, matches!(self.mode, Repeat))?;
        video.render_background(aspect);
        Ok(visible || !self.transparent)
    }
}

pub(crate) type SharedSceneBackground = std::rc::Rc<std::cell::RefCell<SceneBackground>>;

pub type LocalSceneTask = LocalTask<Result<NextScene>>;

fn hdr_scene_input(
    enabled: bool,
    scratch: &mut Option<crate::core::MSRenderTarget>,
    viewport: (i32, i32, i32, i32),
    output: Option<RenderTarget>,
) -> Option<RenderTarget> {
    if !enabled || output.is_none() || viewport.2 <= 0 || viewport.3 <= 0 {
        *scratch = None;
        return output;
    }
    let size = (viewport.2 as u32, viewport.3 as u32);
    if scratch.as_ref().map(crate::core::MSRenderTarget::dimensions) != Some(size) {
        *scratch = Some(crate::core::MSRenderTarget::new_hdr(size, 1));
    }
    scratch.as_ref().map(crate::core::MSRenderTarget::input)
}

fn finish_hdr_scene(
    scratch: &mut Option<crate::core::MSRenderTarget>,
    viewport: (i32, i32, i32, i32),
    output: Option<RenderTarget>,
) {
    let Some(frame) = scratch.as_mut() else {
        return;
    };
    frame.map_hdr(&crate::config::HdrLayerSettings::default());
    let aspect = viewport.2 as f32 / viewport.3 as f32;
    set_camera(&Camera2D {
        zoom: vec2(1., aspect),
        viewport: Some(viewport),
        render_target: output,
        ..Default::default()
    });
    clear_background(BLANK);
    draw_texture_ex(
        frame.output().texture,
        -1.,
        -1. / aspect,
        WHITE,
        DrawTextureParams {
            dest_size: Some(vec2(2., 2. / aspect)),
            ..Default::default()
        },
    );
}
