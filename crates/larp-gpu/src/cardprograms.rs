//! With `LARP_CARD_TIMES`: the heaviest compute programs, each with what
//! the host was given for it, to find the programs worth a look in the
//! host compiler's own dumps.
//!
//! Each compute pipeline's program is noted once, when its marks are first
//! named ([`note`]); the report ([`report`]) takes the card's sums of the
//! dispatches by name (`crate::cardzones`) and gives the heaviest
//! [`HEAVIEST`] with:
//!
//! - `vkd3d <hash>`: vkd3d-proton's hash of the DXIL handed to it (FNV-1, as
//!   `crate::shader_replace::fnv1`), the name of its `VKD3D_SHADER_DUMP_PATH`
//!   dumps and of `VKD3D_SHADER_OVERRIDE` files, and the hash ranges of
//!   `VKD3D_SHADER_QUIRKS` lines;
//! - `dxil <n> KB`: the size of that DXIL;
//! - `wave 32` where the DXIL requires 32 lanes a wave (its `PSV0` minimum and
//!   maximum both 32: the host then compiles one width only, spilling or not),
//!   `wave any` where it leaves the width to the driver;
//! - `console w64|w32 v<VGPRs> lds <bytes>`: the program as the console runs it;
//! - `threads XxYxZ`: its group on the console;
//! - `meetings <made>/<left out>`: the group barriers that join the two host
//!   waves of a console wave64 program around LDS (`HostShader::lds_meetings`);
//! - `srvs a.b.c`: the root SRVs the program reads (252 the tables, 253 the
//!   view shifts, 254 the memory directory, 255 the strides);
//! - `replaced` when the code is a replacement's.

use std::collections::HashMap;
use std::sync::Mutex;

/// How many programs the report gives.
pub(crate) const HEAVIEST: usize = 60;

/// What each compute program's marks are named, to the words that follow it in the report.
static PROGRAMS: Mutex<Option<HashMap<&'static str, String>>> = Mutex::new(None);

/// Notes the program of compute pipeline `p`, whose marks go under `name`.
pub(crate) fn note(name: &'static str, p: &crate::pipeline::host::HostPipeline) {
    if !crate::cardzones::times() || !p.compute {
        return;
    }
    let Some(stage) = p.stages.first() else {
        return;
    };
    if PROGRAMS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|m| m.contains_key(name))
    {
        return;
    }
    let shader = &stage.shader;
    let text = match shader.translated() {
        Some(t) => traits(&t.host, t.threads, t.replaced, shader.console_compute()),
        None => "not translated".to_owned(),
    };
    PROGRAMS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(name, text);
}

/// The words for one program; `console` as `Shader::console_compute`.
fn traits(
    host: &larp_shader::emit::HostShader,
    threads: Option<[u32; 3]>,
    replaced: bool,
    console: Option<(bool, u16, u32)>,
) -> String {
    let mut out = format!(
        "vkd3d {:016x} dxil {} KB wave {}",
        crate::shader_replace::fnv1(&host.dxil),
        host.dxil.len().div_ceil(1024),
        match wave_sizes(&host.dxil) {
            Some((min, max)) if min == max && min != 0 => min.to_string(),
            Some((0, _)) => "any".to_owned(),
            Some((min, max)) => format!("{min}-{max}"),
            None => "?".to_owned(),
        }
    );
    if let Some((wave64, vgprs, lds)) = console {
        out += &format!(
            " console {} v{vgprs} lds {lds}",
            if wave64 { "w64" } else { "w32" }
        );
    }
    if let Some([x, y, z]) = threads {
        out += &format!(" threads {x}x{y}x{z}");
    }
    if host.lds_meetings != [0, 0] {
        out += &format!(
            " meetings {}/{}",
            host.lds_meetings[0], host.lds_meetings[1]
        );
    }
    if !host.root_srvs.is_empty() {
        let srvs: Vec<String> = host.root_srvs.iter().map(u8::to_string).collect();
        out += &format!(" srvs {}", srvs.join("."));
    }
    if replaced {
        out += " replaced";
    }
    out
}

/// The wave sizes a DXIL container's `PSV0` allows (minimum, maximum; 0 and
/// `u32::MAX` where it names none): runtime info from byte 4 on, the sizes
/// at 16 and 20 of it.
fn wave_sizes(dxil: &[u8]) -> Option<(u32, u32)> {
    use larp_shader::{Container, FourCC};
    let c = Container::parse(dxil).ok()?;
    let psv = c.part(FourCC::PSV0)?.data;
    let at = |o: usize| Some(u32::from_le_bytes(psv.get(4 + o..8 + o)?.try_into().ok()?));
    Some((at(16)?, at(20)?))
}

/// One line of the heaviest compute programs, from the card's sums of
/// everything that ran (ms a frame, stretches a frame, the longest stretch
/// in ms, name; heaviest first), over `frames` frames.
pub(crate) fn report(all: &[(f64, f64, f64, String)], frames: f64) {
    let programs = PROGRAMS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(programs) = programs.as_ref() else {
        return;
    };
    let (mut ms_all, mut kinds) = (0.0, 0usize);
    let mut heaviest: Vec<String> = Vec::new();
    for (ms, stretches, longest, name) in all {
        let (program, queue) = match name.strip_suffix(" (compute queue)") {
            Some(program) => (program, " compute queue"),
            None => (name.as_str(), ""),
        };
        let Some(words) = programs.get(program) else {
            continue;
        };
        ms_all += ms;
        kinds += 1;
        if heaviest.len() < HEAVIEST {
            let us = ms * 1e3 / stretches.max(f64::MIN_POSITIVE);
            heaviest.push(format!(
                "{program} {ms:.3} ({stretches:.1}, {us:.1} us, {longest:.3}){queue} {words}"
            ));
        }
    }
    tracing::info!(
        "the heaviest compute programs (LARP_CARD_TIMES), per frame over {frames:.0} frames: {ms_all:.3} ms in {kinds} \
         programs; the heaviest {} as ms a frame (stretches a frame, microseconds a stretch, the longest stretch in ms) \
         and what the host was given: {}",
        heaviest.len(),
        heaviest.join("; ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave_sizes_of_a_bare_container_are_unknown() {
        assert_eq!(wave_sizes(&[]), None);
        assert_eq!(wave_sizes(b"DXBC"), None);
    }
}
