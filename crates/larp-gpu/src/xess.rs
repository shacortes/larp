//! Intel XeSS Super Resolution in place of the title's FidelityFX upscaler:
//! the fourth answer of [`crate::dlss`] (`LARP_UPSCALER=xess`), whose entry
//! points pass a context made for XeSS here.
//!
//! The runtime is `libxess.dll` of Intel's XeSS SDK, from the folder
//! `LARP_XESS_PATH` names, else `xess\` beside `larp.exe`. It is loaded and
//! called by function pointer, not linked: nothing of Intel's is part of
//! this program. Its API is the public one of the SDK's headers (`xess.h`,
//! `xess_d3d12.h`).
//!
//! As DLSS, XeSS is made at the title's first dispatch, when the sizes and
//! the inputs are known, and made again for other ones: a XeSS context is
//! initialised for one output size, quality setting and set of flags. The
//! title's jitter queries are answered as FSR answers them
//! ([`crate::dlss::query`]); XeSS takes the same jitter (in pixels of the
//! render size, the projection shifted the same way) and the same motion
//! vectors (from this frame to the last, scaled to pixels by the title's
//! scale: `xessSetVelocityScale`).
//!
//! The runtime states that it records no barriers: inputs are to be
//! readable by a compute shader and the output writable, which is how the
//! title's host textures are put for the dispatch ([`crate::dlss`]
//! `input_resource`, `output_resource`). It sets a descriptor heap, a root
//! signature and pipelines of its own on the list: the title's next draw
//! sets its own again (`after_foreign`).
//!
//! Which kernels run is the runtime's pick. On an Intel card under Windows
//! it takes the driver's (`igxess2.dll`, XMX); where the driver has none
//! (any other vendor, and Intel cards under Wine and vkd3d-proton, which
//! have no Intel extension layer) it runs its built-in compute shaders,
//! which need shader model 6.4. [`prepare`] says which was found.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

use crate::object::This;

/// `xess_result_t`: 0 success, above 0 warnings, below 0 errors.
const SUCCESS: i32 = 0;
const WARNING_OLD_DRIVER: i32 = 2;

/// `xess_quality_settings_t`.
const QUALITY_ULTRA_PERFORMANCE: u32 = 100;
const QUALITY_PERFORMANCE: u32 = 101;
const QUALITY_BALANCED: u32 = 102;
const QUALITY_QUALITY: u32 = 103;
const QUALITY_ULTRA_QUALITY: u32 = 104;
const QUALITY_ULTRA_QUALITY_PLUS: u32 = 105;
const QUALITY_AA: u32 = 106;

/// `xess_init_flags_t`.
const INIT_HIGH_RES_MV: u32 = 1 << 0;
const INIT_INVERTED_DEPTH: u32 = 1 << 1;
const INIT_EXPOSURE_SCALE_TEXTURE: u32 = 1 << 2;
const INIT_RESPONSIVE_PIXEL_MASK: u32 = 1 << 3;
const INIT_LDR_INPUT_COLOR: u32 = 1 << 6;
const INIT_JITTERED_MV: u32 = 1 << 7;
const INIT_ENABLE_AUTOEXPOSURE: u32 = 1 << 8;

/// FidelityFX create flags of the title's context (`ffx_upscale.h`).
const FFX_HDR: u32 = 1 << 0;
const FFX_DISPLAY_RESOLUTION_MV: u32 = 1 << 1;
const FFX_MV_JITTERED: u32 = 1 << 2;
const FFX_DEPTH_INVERTED: u32 = 1 << 3;
const FFX_AUTO_EXPOSURE: u32 = 1 << 5;
const FFX_OK: u32 = 0;
const FFX_ERROR: u32 = 1;

/// `xess_version_t`.
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Version {
    major: u16,
    minor: u16,
    patch: u16,
    reserved: u16,
}

/// `xess_d3d12_init_params_t`.
#[repr(C)]
struct InitParams {
    output: [u32; 2],
    quality: u32,
    flags: u32,
    creation_node_mask: u32,
    visible_node_mask: u32,
    temp_buffer_heap: *mut c_void,
    buffer_heap_offset: u64,
    temp_texture_heap: *mut c_void,
    texture_heap_offset: u64,
    pipeline_library: *mut c_void,
}

/// `xess_d3d12_execute_params_t`.
#[repr(C)]
struct ExecuteParams {
    color: *mut c_void,
    velocity: *mut c_void,
    depth: *mut c_void,
    exposure_scale: *mut c_void,
    responsive_mask: *mut c_void,
    output: *mut c_void,
    jitter: [f32; 2],
    exposure: f32,
    reset_history: u32,
    input: [u32; 2],
    input_color_base: [u32; 2],
    input_velocity_base: [u32; 2],
    input_depth_base: [u32; 2],
    input_mask_base: [u32; 2],
    reserved0: [u32; 2],
    output_color_base: [u32; 2],
    descriptor_heap: *mut c_void,
    descriptor_heap_offset: u32,
}

const _: () = {
    assert!(std::mem::size_of::<InitParams>() == 64);
    assert!(std::mem::offset_of!(ExecuteParams, jitter) == 48);
    assert!(std::mem::offset_of!(ExecuteParams, descriptor_heap) == 120);
    assert!(std::mem::size_of::<ExecuteParams>() == 136);
};

type Handle = *mut c_void;
type LogCallback = unsafe extern "C" fn(message: *const u8, level: u32);

/// The runtime's exports (`xess.h`, `xess_d3d12.h`).
struct Api {
    create: unsafe extern "C" fn(device: *mut c_void, context: *mut Handle) -> i32,
    init: unsafe extern "C" fn(context: Handle, params: *const InitParams) -> i32,
    execute: unsafe extern "C" fn(context: Handle, list: *mut c_void, params: *const ExecuteParams) -> i32,
    destroy: unsafe extern "C" fn(context: Handle) -> i32,
    velocity_scale: unsafe extern "C" fn(context: Handle, x: f32, y: f32) -> i32,
    exposure_multiplier: unsafe extern "C" fn(context: Handle, scale: f32) -> i32,
    logging: unsafe extern "C" fn(context: Handle, level: u32, callback: LogCallback) -> i32,
    optimal_driver: unsafe extern "C" fn(context: Handle) -> i32,
    xefx_version: unsafe extern "C" fn(context: Handle, version: *mut Version) -> i32,
    version: Version,
}

static API: OnceLock<Api> = OnceLock::new();
static PREPARED: OnceLock<Result<String, String>> = OnceLock::new();
/// One caller of the runtime at a time.
static LOCK: Mutex<()> = Mutex::new(());

/// `xess_result_t` by its name in `xess.h`.
fn result_text(result: i32) -> String {
    let name = match result {
        1 => "WARNING_NONEXISTING_FOLDER",
        2 => "WARNING_OLD_DRIVER",
        0 => "SUCCESS",
        -1 => "ERROR_UNSUPPORTED_DEVICE",
        -2 => "ERROR_UNSUPPORTED_DRIVER",
        -3 => "ERROR_UNINITIALIZED",
        -4 => "ERROR_INVALID_ARGUMENT",
        -5 => "ERROR_DEVICE_OUT_OF_MEMORY",
        -6 => "ERROR_DEVICE",
        -7 => "ERROR_NOT_IMPLEMENTED",
        -8 => "ERROR_INVALID_CONTEXT",
        -9 => "ERROR_OPERATION_IN_PROGRESS",
        -10 => "ERROR_UNSUPPORTED",
        -11 => "ERROR_CANT_LOAD_LIBRARY",
        -12 => "ERROR_WRONG_CALL_ORDER",
        -1000 => "ERROR_UNKNOWN",
        _ => return format!("{result}"),
    };
    format!("{name} ({result})")
}

/// The runtime's messages, the first 50.
unsafe extern "C" fn message(text: *const u8, level: u32) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if text.is_null() || SAID.fetch_add(1, Relaxed) >= 50 {
        return;
    }
    // SAFETY: the runtime passes a terminated string, valid for the call.
    let text = unsafe { std::ffi::CStr::from_ptr(text.cast()) }.to_string_lossy();
    let text = text.trim_end();
    match level {
        3 => tracing::error!("XeSS: the runtime says: {text}"),
        2 => tracing::warn!("XeSS: the runtime says: {text}"),
        _ => tracing::debug!("XeSS: the runtime says: {text}"),
    }
}

/// The DLL to load, or why there is none to look for.
fn library_path() -> Result<String, String> {
    let named = std::env::var("LARP_XESS_PATH").ok().filter(|p| !p.trim().is_empty());
    let folder = match &named {
        Some(folder) => folder.trim().to_owned(),
        None => {
            let exe = std::env::current_exe().map_err(|e| format!("the executable's folder is not known ({e})"))?;
            exe.parent().map(|d| d.join("xess").display().to_string()).ok_or("the executable has no folder")?
        }
    };
    let dll = format!(r"{}\libxess.dll", folder.trim_end_matches(['\\', '/']));
    if !std::path::Path::new(&dll).is_file() {
        return Err(match named {
            Some(_) => format!("no {dll}"),
            None => "LARP_XESS_PATH unset (and no xess\\ folder beside the executable)".to_owned(),
        });
    }
    Ok(dll)
}

fn load() -> Result<String, String> {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
    let host = crate::host::host().ok_or("no host D3D12 device")?;
    let path = library_path()?;
    let w: Vec<u16> = path.encode_utf16().chain(Some(0)).collect();
    // SAFETY: a terminated path.
    let module = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
    if module.is_null() {
        return Err(format!("{path} could not be loaded"));
    }
    let export = |name: &std::ffi::CStr| {
        // SAFETY: a loaded module and a terminated name.
        match unsafe { GetProcAddress(module, name.as_ptr().cast()) } {
            Some(f) => Ok(f as usize),
            None => Err(format!("{path} has no {}", name.to_string_lossy())),
        }
    };
    // SAFETY: the runtime's exports, of these signatures (`xess.h`,
    // `xess_d3d12.h`).
    let mut api = unsafe {
        use std::mem::transmute as t;
        Api {
            create: t::<usize, _>(export(c"xessD3D12CreateContext")?),
            init: t::<usize, _>(export(c"xessD3D12Init")?),
            execute: t::<usize, _>(export(c"xessD3D12Execute")?),
            destroy: t::<usize, _>(export(c"xessDestroyContext")?),
            velocity_scale: t::<usize, _>(export(c"xessSetVelocityScale")?),
            exposure_multiplier: t::<usize, _>(export(c"xessSetExposureMultiplier")?),
            logging: t::<usize, _>(export(c"xessSetLoggingCallback")?),
            optimal_driver: t::<usize, _>(export(c"xessIsOptimalDriver")?),
            xefx_version: t::<usize, _>(export(c"xessGetIntelXeFXVersion")?),
            version: Version::default(),
        }
    };
    // SAFETY: `xessGetVersion(xess_version_t*)`.
    let get_version: unsafe extern "C" fn(*mut Version) -> i32 = unsafe { std::mem::transmute(export(c"xessGetVersion")?) };
    // SAFETY: the export, writing our structure.
    unsafe { get_version(&mut api.version) };
    let v = api.version;
    // A context made and destroyed: whether the runtime takes this device,
    // and whose kernels it runs.
    let _held = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut probe: Handle = std::ptr::null_mut();
    // SAFETY: the host device and our out pointer.
    let result = unsafe { (api.create)(host.device.as_raw(), &mut probe) };
    if result < SUCCESS || probe.is_null() {
        return Err(format!("XeSS {}.{}.{} ({path}) refuses this device: {}", v.major, v.minor, v.patch, result_text(result)));
    }
    let mut xefx = Version::default();
    // SAFETY: a context the runtime made, our structure.
    let (driver, _) = unsafe { ((api.optimal_driver)(probe), (api.xefx_version)(probe, &mut xefx)) };
    // SAFETY: the context made above, used by nothing.
    unsafe { (api.destroy)(probe) };
    let kernels = if xefx.major != 0 || xefx.minor != 0 || xefx.patch != 0 {
        format!("the driver's kernels (XeFX {}.{}.{})", xefx.major, xefx.minor, xefx.patch)
    } else {
        "the runtime's built-in kernels (no driver library: compute shaders, shader model 6.4)".to_owned()
    };
    let driver = match driver {
        SUCCESS => String::new(),
        WARNING_OLD_DRIVER => "; the runtime finds the driver not the best for it (WARNING_OLD_DRIVER)".to_owned(),
        other => format!("; driver check: {}", result_text(other)),
    };
    let _ = API.set(api);
    Ok(format!("XeSS {}.{}.{} {path}; {kernels}{driver}", v.major, v.minor, v.patch))
}

/// Loads the runtime once the host device is made and checks that it makes
/// a context on it. Ok: the line to print; Err: why it is not used. Calling
/// again returns the first answer.
pub fn prepare() -> Result<String, String> {
    PREPARED.get_or_init(load).clone()
}

/// The runtime can answer: [`prepare`] found it and it took the device.
pub fn ready() -> bool {
    PREPARED.get().is_some_and(Result::is_ok)
}

/// The runtime's version, for the settings menu.
pub fn version() -> Option<String> {
    let v = API.get()?.version;
    Some(format!("XeSS {}.{}.{}", v.major, v.minor, v.patch))
}

/// The quality setting for a render-to-output ratio: the one whose own
/// ratio is nearest (XeSS 1.3's: 3.0x, 2.3x, 2.0x, 1.7x, 1.5x, 1.3x, 1x).
/// The render size is the layer's (`LARP_UPSCALER_SCALE`), passed at each
/// execution; the setting picks the runtime's tuning for it.
fn quality(ratio: f32) -> u32 {
    match ratio {
        r if r >= 0.88 => QUALITY_AA,
        r if r >= 0.72 => QUALITY_ULTRA_QUALITY_PLUS, // 0.769
        r if r >= 0.63 => QUALITY_ULTRA_QUALITY,      // 0.667
        r if r >= 0.54 => QUALITY_QUALITY,            // 0.588
        r if r >= 0.47 => QUALITY_BALANCED,           // 0.5
        r if r >= 0.38 => QUALITY_PERFORMANCE,        // 0.435
        _ => QUALITY_ULTRA_PERFORMANCE,               // 0.333
    }
}

fn quality_name(quality: u32) -> &'static str {
    match quality {
        QUALITY_AA => "native anti-aliasing",
        QUALITY_ULTRA_QUALITY_PLUS => "ultra quality plus",
        QUALITY_ULTRA_QUALITY => "ultra quality",
        QUALITY_QUALITY => "quality",
        QUALITY_BALANCED => "balanced",
        QUALITY_PERFORMANCE => "performance",
        _ => "ultra performance",
    }
}

/// What a runtime context is initialised for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Made {
    output: [u32; 2],
    quality: u32,
    flags: u32,
}

/// A XeSS context, initialised. Destroyed when the last share goes: the
/// title's context's, and each host list's that recorded an execution of
/// it ([`crate::host::HostList::hold`]), let go once it has run.
struct Runtime {
    handle: usize,
    made: Made,
    /// The dispatch whose history the next one can follow; 0, none.
    next_dispatch: AtomicU64,
    /// The velocity scale and exposure multiplier last set (bits).
    velocity_scale: [AtomicU32; 2],
    exposure_multiplier: AtomicU32,
}

impl Drop for Runtime {
    fn drop(&mut self) {
        let Some(api) = API.get() else { return };
        let _held = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a context the runtime made, used by nothing still to run.
        let result = unsafe { (api.destroy)(self.handle as Handle) };
        if result < SUCCESS {
            tracing::warn!(result = %result_text(result), "XeSS: a context could not be destroyed");
        }
        DESTROYED.fetch_add(1, Relaxed);
    }
}

/// The XeSS side of a context the title made.
pub(crate) struct Context {
    runtime: Mutex<Option<Arc<Runtime>>>,
    /// What the last runtime context that could not be made was asked for:
    /// not tried again as long as the title asks the same.
    refused: Mutex<Option<Made>>,
    dispatches: AtomicU64,
}

pub(crate) fn create() -> Context {
    Context { runtime: Mutex::new(None), refused: Mutex::new(None), dispatches: AtomicU64::new(0) }
}

/// Since the start: runtime contexts made and destroyed.
static CREATED: AtomicU64 = AtomicU64::new(0);
static DESTROYED: AtomicU64 = AtomicU64::new(0);
/// Since the last report: executions recorded, failed, with a history
/// reset, and dispatches with nothing recorded.
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static RESETS: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);

fn once_failed(what: &str, result: i32) {
    FAILED.fetch_add(1, Relaxed);
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::error!(
            what,
            result = %result_text(result),
            "XeSS: a call failed; the title's upscaled picture is not written (said once; counted)"
        );
    }
}

/// `LARP_XESS_JITTER=negate`: the jitter passed with its sign turned (for
/// telling a jitter convention apart from the picture).
fn negate_jitter() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::word_in("LARP_XESS_JITTER", std::env::var_os("LARP_XESS_JITTER").as_deref(), &["negate"]).is_some())
}

/// `LARP_XESS_REACTIVE_MASK=1`: the title's reactive mask passed as XeSS's
/// responsive pixel mask (off unless asked: Intel's guide asks that the
/// mask be used only where it clearly helps).
fn reactive_mask() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_XESS_REACTIVE_MASK"))
}

/// What the card's time in an execution goes under (`crate::cardzones`).
pub(crate) const CARD_UPSCALING: &str = "layer: XeSS upscaling";

/// A runtime context for `made`, with the runtime's messages taken.
fn make(api: &Api, made: Made) -> Option<Runtime> {
    let _zone = larp_tracy::zone!("upscaler: make the XeSS context");
    let host = crate::host::host()?;
    let mut handle: Handle = std::ptr::null_mut();
    host.log_video_memory("right before the XeSS context is made");
    // SAFETY: the host device and our out pointer.
    let result = unsafe { (api.create)(host.device.as_raw(), &mut handle) };
    if result < SUCCESS || handle.is_null() {
        once_failed("creating the context", result);
        return None;
    }
    // SAFETY: the context made above; a callback that lives as long as the
    // program.
    unsafe { (api.logging)(handle, 1, message) };
    let params = InitParams {
        output: made.output,
        quality: made.quality,
        flags: made.flags,
        creation_node_mask: 0,
        visible_node_mask: 0,
        temp_buffer_heap: std::ptr::null_mut(),
        buffer_heap_offset: 0,
        temp_texture_heap: std::ptr::null_mut(),
        texture_heap_offset: 0,
        pipeline_library: std::ptr::null_mut(),
    };
    let started = std::time::Instant::now();
    // SAFETY: the context and our parameters. The runtime makes its
    // resources and pipelines here, on the device, not on a list.
    let result = unsafe { (api.init)(handle, &params) };
    host.log_video_memory("right after the XeSS context is made");
    if result < SUCCESS {
        // SAFETY: the context made above, used by nothing.
        unsafe { (api.destroy)(handle) };
        once_failed("initialising the context", result);
        return None;
    }
    CREATED.fetch_add(1, Relaxed);
    tracing::info!(
        output = format_args!("{}x{}", made.output[0], made.output[1]),
        quality = quality_name(made.quality),
        flags = format_args!("{:#x}", made.flags),
        auto_exposure = made.flags & INIT_ENABLE_AUTOEXPOSURE != 0,
        exposure_texture = made.flags & INIT_EXPOSURE_SCALE_TEXTURE != 0,
        responsive_mask = made.flags & INIT_RESPONSIVE_PIXEL_MASK != 0,
        result = %result_text(result),
        ms = started.elapsed().as_millis() as u64,
        "XeSS: context made"
    );
    Some(Runtime {
        handle: handle as usize,
        made,
        next_dispatch: AtomicU64::new(0),
        velocity_scale: [AtomicU32::new(1.0f32.to_bits()), AtomicU32::new(1.0f32.to_bits())],
        exposure_multiplier: AtomicU32::new(1.0f32.to_bits()),
    })
}

fn read<T: Copy>(desc: *const u8, offset: usize) -> T {
    // SAFETY: a field of the description the title passed, by the layout
    // of `ffx_upscale.h` (`ffxDispatchDescUpscale`).
    unsafe { desc.add(offset).cast::<T>().read_unaligned() }
}

/// `ffxDispatch` on a XeSS context: a XeSS execution recorded into the
/// title's host list where the dispatch stands, from the title's
/// description (`ffxDispatchDescUpscale`).
pub(crate) fn dispatch(ctx: &Context, ctx_flags: u32, desc: *const u8, title_list: This) -> u32 {
    let _zone = larp_tracy::zone!("upscaler: XeSS execute");
    let Some(api) = API.get() else { return FFX_ERROR };
    // `FfxApiResource`: the resource first, its state at 0x28, 0x30 bytes
    // each: colour, depth, motion vectors, exposure, reactive, transparency
    // and composition, output.
    let resource = |offset: usize| read::<usize>(desc, offset) as This;
    let (t_color, t_depth, t_vectors, t_exposure, t_reactive, t_out) =
        (resource(0x18), resource(0x48), resource(0x78), resource(0xA8), resource(0xD8), resource(0x138));
    let reactive_state: u32 = read(desc, 0xD8 + 0x28);
    let mut jitter: [f32; 2] = [read(desc, 0x168), read(desc, 0x16C)];
    if negate_jitter() {
        jitter = [-jitter[0], -jitter[1]];
    }
    let scale: [f32; 2] = [read(desc, 0x170), read(desc, 0x174)];
    let scale = scale.map(|s| if s == 0.0 { 1.0 } else { s });
    let render: [u32; 2] = [read(desc, 0x178), read(desc, 0x17C)];
    let upscale: [u32; 2] = [read(desc, 0x180), read(desc, 0x184)];
    let pre_exposure: f32 = read(desc, 0x194);
    let title_reset = read::<u8>(desc, 0x198) != 0;
    let dispatch = ctx.dispatches.fetch_add(1, Relaxed).wrapping_add(1);
    let mut code = FFX_ERROR;
    let mut ran = false;
    crate::list::with_state(title_list, |list, state| {
        ran = true;
        let found = (
            crate::dlss::input_resource(list, t_color),
            crate::dlss::input_resource(list, t_depth),
            crate::dlss::input_resource(list, t_vectors),
            crate::dlss::output_resource(list, t_out),
        );
        let (Some(color), Some(depth), Some(vectors), Some(out)) = found else {
            SKIPPED.fetch_add(1, Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    colour = found.0.is_some(),
                    depth = found.1.is_some(),
                    motion_vectors = found.2.is_some(),
                    output = found.3.is_some(),
                    "XeSS: a dispatch recorded nothing; a resource the title named has no host copy (false), and the \
                     output keeps what it had (said once; counted)"
                );
            }
            return;
        };
        let exposure = crate::dlss::input_resource(list, t_exposure);
        // The title's mask is left as its mask pass wrote it: moved for
        // the execution and back, as for FSR (`crate::fsr`).
        let mask = (reactive_mask() && !t_reactive.is_null() && crate::resource::host_side(t_reactive).is_some())
            .then(|| {
                let moved = (reactive_state & crate::ffx::STATE_COMPUTE_READ == 0)
                    .then(|| (crate::fsr::legacy_state(reactive_state), crate::fsr::legacy_state(crate::ffx::STATE_COMPUTE_READ)));
                if let Some((from, to)) = moved {
                    crate::barriers::title_transition(list, t_reactive as usize, u32::MAX, from, to);
                }
                (crate::dlss::input_resource(list, t_reactive), moved)
            })
            ;
        let mask_host = mask.and_then(|(host, _)| host);
        let auto_exposure = ctx_flags & FFX_AUTO_EXPOSURE != 0 || exposure.is_none();
        let mut flags = 0;
        for (ffx, xess, set) in [
            (FFX_DISPLAY_RESOLUTION_MV, INIT_HIGH_RES_MV, true),
            (FFX_MV_JITTERED, INIT_JITTERED_MV, true),
            (FFX_DEPTH_INVERTED, INIT_INVERTED_DEPTH, true),
            (FFX_HDR, INIT_LDR_INPUT_COLOR, false),
        ] {
            if (ctx_flags & ffx != 0) == set {
                flags |= xess;
            }
        }
        flags |= if auto_exposure { INIT_ENABLE_AUTOEXPOSURE } else { INIT_EXPOSURE_SCALE_TEXTURE };
        if mask_host.is_some() {
            flags |= INIT_RESPONSIVE_PIXEL_MASK;
        }
        let wanted = Made { output: upscale, quality: quality(render[0] as f32 / upscale[0].max(1) as f32), flags };
        // The runtime context for these, made here if it is not yet.
        let (runtime, old) = {
            let mut slot = ctx.runtime.lock().unwrap_or_else(|e| e.into_inner());
            let mut refused = ctx.refused.lock().unwrap_or_else(|e| e.into_inner());
            if slot.as_ref().is_some_and(|r| r.made == wanted) {
                (slot.clone(), None)
            } else if *refused == Some(wanted) {
                (None, slot.take())
            } else {
                let made = {
                    let _held = LOCK.lock().unwrap_or_else(|e| e.into_inner());
                    make(api, wanted)
                };
                *refused = made.is_none().then_some(wanted);
                let runtime = made.map(Arc::new);
                let old = std::mem::replace(&mut *slot, runtime.clone());
                (runtime, old)
            }
        };
        // The context's share of one replaced goes outside the lock.
        drop(old);
        let put_back = |list: &crate::host::HostList| {
            if let Some((_, Some((from, to)))) = mask {
                crate::barriers::title_transition(list, t_reactive as usize, u32::MAX, to, from);
            }
        };
        let Some(runtime) = runtime else {
            put_back(list);
            return;
        };
        {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                // SAFETY: live host resources.
                let format = |r: &ID3D12Resource| unsafe { r.GetDesc() }.Format.0;
                tracing::info!(
                    render = format_args!("{}x{}", render[0], render[1]),
                    upscale = format_args!("{}x{}", upscale[0], upscale[1]),
                    colour_format = format(color),
                    output_format = format(out),
                    depth_format = format(depth),
                    vectors_format = format(vectors),
                    exposure_given = exposure.is_some(),
                    mask = mask_host.is_some(),
                    motion_scale = format_args!("{} {}", scale[0], scale[1]),
                    pre_exposure,
                    high_res_vectors = flags & INIT_HIGH_RES_MV != 0,
                    "XeSS: the first execution's inputs (DXGI format numbers)"
                );
            }
        }
        crate::cardzones::own(list, CARD_UPSCALING);
        let reset = title_reset || runtime.next_dispatch.load(Relaxed) != dispatch;
        let params = ExecuteParams {
            color: color.as_raw(),
            velocity: vectors.as_raw(),
            depth: depth.as_raw(),
            exposure_scale: if auto_exposure { std::ptr::null_mut() } else { exposure.map_or(std::ptr::null_mut(), Interface::as_raw) },
            responsive_mask: mask_host.map_or(std::ptr::null_mut(), Interface::as_raw),
            output: out.as_raw(),
            jitter,
            exposure: 1.0,
            reset_history: u32::from(reset),
            input: render,
            input_color_base: [0; 2],
            input_velocity_base: [0; 2],
            input_depth_base: [0; 2],
            input_mask_base: [0; 2],
            reserved0: [0; 2],
            output_color_base: [0; 2],
            descriptor_heap: std::ptr::null_mut(),
            descriptor_heap_offset: 0,
        };
        // The colour is the scene's times the pre-exposure: taken out
        // again by the multiplier (Intel's guide, "Exposure Multiplier").
        let multiplier = if pre_exposure.is_finite() && pre_exposure > 0.0 { 1.0 / pre_exposure } else { 1.0 };
        let result = {
            let _held = LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let handle = runtime.handle as Handle;
            if [0, 1].map(|i| runtime.velocity_scale[i].swap(scale[i].to_bits(), Relaxed)) != scale.map(f32::to_bits) {
                // SAFETY: a live context.
                unsafe { (api.velocity_scale)(handle, scale[0], scale[1]) };
            }
            if runtime.exposure_multiplier.swap(multiplier.to_bits(), Relaxed) != multiplier.to_bits() {
                // SAFETY: a live context.
                unsafe { (api.exposure_multiplier)(handle, multiplier) };
            }
            // SAFETY: a live context, an open host list and live host
            // resources in the layouts the runtime asks.
            unsafe { (api.execute)(handle, list.list.as_raw(), &params) }
        };
        runtime.next_dispatch.store(if result >= SUCCESS { dispatch.wrapping_add(1) } else { 0 }, Relaxed);
        put_back(list);
        // The runtime left the list in a state of its own.
        state.after_foreign(list);
        // The list's run needs the context: destroyed only after it.
        list.hold(Box::new(runtime.clone()));
        if result < SUCCESS {
            once_failed("executing", result);
            crate::cardzones::own(list, crate::cardzones::AFTER_UPSCALER);
            return;
        }
        EVALUATED.fetch_add(1, Relaxed);
        RESETS.fetch_add(u64::from(reset), Relaxed);
        code = FFX_OK;
        crate::sharpen::record(list, state, out.as_raw(), ctx_flags & FFX_HDR != 0);
        // The frame's depth, motion vectors and camera, for the frame
        // generated at its present.
        crate::dlssfg::dispatched(
            list,
            title_list,
            &crate::dlssfg::Dispatched {
                depth: t_depth,
                vectors: t_vectors,
                render,
                upscale,
                vectors_scale: scale,
                jitter,
                reset,
                planes: [read(desc, 0x19C), read(desc, 0x1A0)],
                fov: read(desc, 0x1A4),
                depth_inverted: ctx_flags & FFX_DEPTH_INVERTED != 0,
                vectors_jittered: ctx_flags & FFX_MV_JITTERED != 0,
                vectors_at_output: ctx_flags & FFX_DISPLAY_RESOLUTION_MV != 0,
            },
        );
        crate::cardzones::own(list, crate::cardzones::AFTER_UPSCALER);
    });
    if !ran {
        SKIPPED.fetch_add(1, Relaxed);
    }
    code
}

/// The XeSS part of the upscaler's report line (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) -> String {
    let per = |v: &AtomicU64| v.swap(0, Relaxed) as f64 / frames;
    format!(
        "XeSS {:.2} executed, {:.2} failed, {:.2} resets, {:.2} with nothing recorded; since the start {} contexts made, {} destroyed",
        per(&EVALUATED),
        per(&FAILED),
        per(&RESETS),
        per(&SKIPPED),
        CREATED.load(Relaxed),
        DESTROYED.load(Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The layer's named render sizes (`LARP_UPSCALER_SCALE`), on the
    /// title's grid a little to either side, each take the XeSS setting of
    /// the same ratio.
    #[test]
    fn each_named_render_size_takes_the_setting_of_its_ratio() {
        for (ratio, wanted) in [
            (1.0, QUALITY_AA),
            (0.77, QUALITY_ULTRA_QUALITY_PLUS),
            (0.667, QUALITY_ULTRA_QUALITY),
            (0.58, QUALITY_QUALITY),
            (0.5, QUALITY_BALANCED),
            (0.435, QUALITY_PERFORMANCE),
            (0.333, QUALITY_ULTRA_PERFORMANCE),
        ] {
            for off in [-0.01, 0.0, 0.01] {
                assert_eq!(quality(ratio + off), wanted, "{ratio} {off}");
            }
        }
    }

    #[test]
    fn a_result_is_shown_with_its_name() {
        assert_eq!(result_text(-1), "ERROR_UNSUPPORTED_DEVICE (-1)");
        assert_eq!(result_text(2), "WARNING_OLD_DRIVER (2)");
        assert_eq!(result_text(77), "77");
    }
}
