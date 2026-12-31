//! Software fallback for AVX2 integer operations and F16C conversions.
//!
//! This is an exception-time interpreter: the title's original instruction
//! remains in place; an illegal-instruction exception decodes and executes
//! the supported operation against the faulting thread's saved register
//! context. AVX upper halves live in Windows XState feature 2, not in the
//! fixed CONTEXT::VectorRegister array.

use std::ffi::c_void;

use iced_x86::{Decoder, DecoderError, DecoderOptions, Mnemonic, OpKind, Register};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, M128A, ReadProcessMemory, WriteProcessMemory,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const PAGE_SIZE: u64 = 4096;
const CONTEXT_XSTATE: u32 = 0x40;
const XSTATE_AVX: u32 = 2;
const XSTATE_MASK_AVX: u64 = 1 << XSTATE_AVX;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetXStateFeaturesMask(context: *mut CONTEXT, mask: *mut u64) -> i32;
    fn LocateXStateFeature(context: *mut CONTEXT, feature_id: u32, length: *mut u32) -> *mut c_void;
    fn SetXStateFeaturesMask(context: *mut CONTEXT, mask: u64) -> i32;
}

#[derive(Clone, Copy)]
struct XStateArea {
    upper: *mut M128A,
    mask: u64,
}

fn xstate_area(ctx: &mut CONTEXT) -> Option<XStateArea> {
    if ctx.ContextFlags & CONTEXT_XSTATE == 0 {
        return None;
    }
    let mut mask = 0u64;
    // SAFETY: the exception dispatcher supplied the live context for this thread.
    if unsafe { GetXStateFeaturesMask(ctx, &mut mask) } == 0 {
        return None;
    }
    let mut length = 0u32;
    // SAFETY: XState feature 2 is the architectural AVX upper-YMM area.
    let upper = unsafe { LocateXStateFeature(ctx, XSTATE_AVX, &mut length) };
    if upper.is_null() || length < (16 * size_of::<M128A>()) as u32 {
        return None;
    }
    Some(XStateArea { upper: upper.cast(), mask })
}

fn read_vec_reg(ctx: &mut CONTEXT, index: usize, width: usize) -> Option<[u8; 32]> {
    if index >= 16 || !matches!(width, 8 | 16 | 32) {
        return None;
    }
    let mut out = [0u8; 32];
    let xmm = unsafe { *ctx.Anonymous.FltSave.XmmRegisters.get(index)? };
    out[0..8].copy_from_slice(&xmm.Low.to_le_bytes());
    out[8..16].copy_from_slice(&xmm.High.to_le_bytes());
    if width == 32 {
        let area = xstate_area(ctx)?;
        if area.mask & XSTATE_MASK_AVX != 0 {
            // SAFETY: LocateXStateFeature returned a 16-element M128A array.
            let high = unsafe { *area.upper.add(index) };
            out[16..24].copy_from_slice(&high.Low.to_le_bytes());
            out[24..32].copy_from_slice(&high.High.to_le_bytes());
        }
    }
    Some(out)
}

fn write_vec_reg(ctx: &mut CONTEXT, index: usize, value: &[u8; 32], width: usize) -> bool {
    if index >= 16 || !matches!(width, 16 | 32) {
        return false;
    }
    let Some(area) = xstate_area(ctx) else { return false };
    if area.mask & XSTATE_MASK_AVX == 0 {
        // Mark AVX state present before changing it, so a failed update does
        // not leave a half-written register file with an unchanged RIP.
        // SAFETY: this is the extended exception CONTEXT for the faulting thread.
        if unsafe { SetXStateFeaturesMask(ctx, area.mask | XSTATE_MASK_AVX) } == 0 {
            return false;
        }
    }
    let xmm = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters[index] };
    xmm.Low = u64::from_le_bytes(value[0..8].try_into().unwrap());
    xmm.High = u64::from_le_bytes(value[8..16].try_into().unwrap()) as i64;
    let high = if width == 32 { &value[16..32] } else { &[0u8; 16][..] };
    // SAFETY: LocateXStateFeature returned the 16-element AVX upper-register array.
    unsafe {
        (*area.upper.add(index)).Low = u64::from_le_bytes(high[0..8].try_into().unwrap());
        (*area.upper.add(index)).High = u64::from_le_bytes(high[8..16].try_into().unwrap()) as i64;
    }
    true
}

fn gpr(ctx: &CONTEXT, number: usize) -> Option<u64> {
    Some(match number {
        0 => ctx.Rax, 1 => ctx.Rcx, 2 => ctx.Rdx, 3 => ctx.Rbx,
        4 => ctx.Rsp, 5 => ctx.Rbp, 6 => ctx.Rsi, 7 => ctx.Rdi,
        8 => ctx.R8, 9 => ctx.R9, 10 => ctx.R10, 11 => ctx.R11,
        12 => ctx.R12, 13 => ctx.R13, 14 => ctx.R14, 15 => ctx.R15,
        _ => return None,
    })
}

fn memory_address(ctx: &CONTEXT, ins: &iced_x86::Instruction) -> Option<u64> {
    if matches!(ins.memory_segment(), Register::FS | Register::GS) {
        // Segment-base addressing needs the thread's TEB base and is deliberately
        // left to the real OS fault path rather than guessed here.
        return None;
    }
    if ins.is_ip_rel_memory_operand() {
        return Some(ins.ip_rel_memory_address());
    }
    let base = ins.memory_base();
    let index = ins.memory_index();
    let mut address = ins.memory_displacement64();
    if base != Register::None {
        if !(base.is_gpr64() || base.is_gpr32()) {
            return None;
        }
        let mut value = gpr(ctx, base.number())?;
        if base.is_gpr32() {
            value &= 0xffff_ffff;
        }
        address = address.wrapping_add(value);
    }
    if index != Register::None {
        if !(index.is_gpr64() || index.is_gpr32()) {
            return None;
        }
        let mut value = gpr(ctx, index.number())?;
        if index.is_gpr32() {
            value &= 0xffff_ffff;
        }
        address = address.wrapping_add(value.wrapping_mul(u64::from(ins.memory_index_scale())));
    }
    Some(address)
}

fn read_memory(_ctx: &CONTEXT, address: u64, out: &mut [u8]) -> bool {
    let mut copied = 0usize;
    // SAFETY: Windows probes the source range; out is a writable slice.
    unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const c_void,
            out.as_mut_ptr().cast(),
            out.len(),
            &mut copied,
        ) != 0 && copied == out.len()
    }
}

fn write_memory(_ctx: &CONTEXT, address: u64, bytes: &[u8]) -> bool {
    let mut copied = 0usize;
    // SAFETY: Windows probes the destination range; bytes is a readable slice.
    unsafe {
        WriteProcessMemory(
            GetCurrentProcess(),
            address as *mut c_void,
            bytes.as_ptr().cast(),
            bytes.len(),
            &mut copied,
        ) != 0 && copied == bytes.len()
    }
}

fn read_vector_operand(
    ctx: &mut CONTEXT,
    ins: &iced_x86::Instruction,
    operand: u32,
    width: usize,
) -> Option<[u8; 32]> {
    match ins.op_kind(operand) {
        OpKind::Register => {
            let reg = ins.op_register(operand);
            if !(reg.is_xmm() || reg.is_ymm()) {
                return None;
            }
            read_vec_reg(ctx, reg.number() as usize, if reg.is_ymm() { 32 } else { 16 })
        }
        OpKind::Memory => {
            let address = memory_address(ctx, ins)?;
            let mut out = [0u8; 32];
            if !read_memory(ctx, address, &mut out[..width]) {
                return None;
            }
            Some(out)
        }
        _ => None,
    }
}

fn write_vector_operand(
    ctx: &mut CONTEXT,
    ins: &iced_x86::Instruction,
    operand: u32,
    value: &[u8; 32],
    width: usize,
) -> bool {
    match ins.op_kind(operand) {
        OpKind::Register => {
            let reg = ins.op_register(operand);
            (reg.is_xmm() || reg.is_ymm())
                && write_vec_reg(ctx, reg.number() as usize, value, width)
        }
        OpKind::Memory => {
            let Some(address) = memory_address(ctx, ins) else { return false };
            write_memory(ctx, address, &value[..width])
        }
        _ => false,
    }
}

fn lane(v: &[u8; 32], at: usize, bytes: usize) -> u64 {
    let mut b = [0u8; 8];
    b[..bytes].copy_from_slice(&v[at..at + bytes]);
    u64::from_le_bytes(b)
}

fn put_lane(v: &mut [u8; 32], at: usize, bytes: usize, value: u64) {
    v[at..at + bytes].copy_from_slice(&value.to_le_bytes()[..bytes]);
}

fn signed_lane(value: u64, bytes: usize) -> i64 {
    let shift = 64 - bytes * 8;
    ((value << shift) as i64) >> shift
}

#[derive(Clone, Copy)]
enum BinaryOp {
    Add(usize), Sub(usize), And, Or, Xor, AndNot,
    Equal(usize), GreaterSigned(usize), MultiplyLow(usize),
    MinUnsigned(usize), MinSigned(usize), MaxUnsigned(usize), MaxSigned(usize),
    AddSatSigned(usize), AddSatUnsigned(usize), SubSatSigned(usize), SubSatUnsigned(usize),
    AverageUnsigned(usize),
}

fn binary_kind(m: Mnemonic) -> Option<BinaryOp> {
    use BinaryOp::*;
    Some(match m {
        Mnemonic::Vpaddb => Add(1), Mnemonic::Vpaddw => Add(2),
        Mnemonic::Vpaddd => Add(4), Mnemonic::Vpaddq => Add(8),
        Mnemonic::Vpsubb => Sub(1), Mnemonic::Vpsubw => Sub(2),
        Mnemonic::Vpsubd => Sub(4), Mnemonic::Vpsubq => Sub(8),
        Mnemonic::Vpand => And, Mnemonic::Vpor => Or,
        Mnemonic::Vpxor => Xor, Mnemonic::Vpandn => AndNot,
        Mnemonic::Vpcmpeqb => Equal(1), Mnemonic::Vpcmpeqw => Equal(2),
        Mnemonic::Vpcmpeqd => Equal(4), Mnemonic::Vpcmpeqq => Equal(8),
        Mnemonic::Vpcmpgtb => GreaterSigned(1), Mnemonic::Vpcmpgtw => GreaterSigned(2),
        Mnemonic::Vpcmpgtd => GreaterSigned(4), Mnemonic::Vpcmpgtq => GreaterSigned(8),
        Mnemonic::Vpmullw => MultiplyLow(2), Mnemonic::Vpmulld => MultiplyLow(4),
        Mnemonic::Vpminub => MinUnsigned(1), Mnemonic::Vpminuw => MinUnsigned(2),
        Mnemonic::Vpminud => MinUnsigned(4), Mnemonic::Vpminsb => MinSigned(1),
        Mnemonic::Vpminsw => MinSigned(2), Mnemonic::Vpminsd => MinSigned(4),
        Mnemonic::Vpmaxub => MaxUnsigned(1), Mnemonic::Vpmaxuw => MaxUnsigned(2),
        Mnemonic::Vpmaxud => MaxUnsigned(4), Mnemonic::Vpmaxsb => MaxSigned(1),
        Mnemonic::Vpmaxsw => MaxSigned(2), Mnemonic::Vpmaxsd => MaxSigned(4),
        Mnemonic::Vpaddsb => AddSatSigned(1), Mnemonic::Vpaddsw => AddSatSigned(2),
        Mnemonic::Vpaddusb => AddSatUnsigned(1), Mnemonic::Vpaddusw => AddSatUnsigned(2),
        Mnemonic::Vpsubsb => SubSatSigned(1), Mnemonic::Vpsubsw => SubSatSigned(2),
        Mnemonic::Vpsubusb => SubSatUnsigned(1), Mnemonic::Vpsubusw => SubSatUnsigned(2),
        Mnemonic::Vpavgb => AverageUnsigned(1), Mnemonic::Vpavgw => AverageUnsigned(2),
        _ => return None,
    })
}

fn do_binary(a: &[u8; 32], b: &[u8; 32], width: usize, op: BinaryOp) -> [u8; 32] {
    let mut out = [0u8; 32];
    let lane_bytes = match op {
        BinaryOp::Add(n) | BinaryOp::Sub(n) | BinaryOp::Equal(n)
        | BinaryOp::GreaterSigned(n) | BinaryOp::MultiplyLow(n)
        | BinaryOp::MinUnsigned(n) | BinaryOp::MinSigned(n)
        | BinaryOp::MaxUnsigned(n) | BinaryOp::MaxSigned(n)
        | BinaryOp::AddSatSigned(n) | BinaryOp::AddSatUnsigned(n)
        | BinaryOp::SubSatSigned(n) | BinaryOp::SubSatUnsigned(n)
        | BinaryOp::AverageUnsigned(n) => n,
        BinaryOp::And | BinaryOp::Or | BinaryOp::Xor | BinaryOp::AndNot => 8,
    };
    for at in (0..width).step_by(lane_bytes) {
        let x = lane(a, at, lane_bytes);
        let y = lane(b, at, lane_bytes);
        let bits = lane_bytes * 8;
        let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        let sx = signed_lane(x, lane_bytes);
        let sy = signed_lane(y, lane_bytes);
        let signed_min = -(1i64 << (bits - 1));
        let signed_max = (1i64 << (bits - 1)) - 1;
        let value = match op {
            BinaryOp::Add(_) => x.wrapping_add(y) & mask,
            BinaryOp::Sub(_) => x.wrapping_sub(y) & mask,
            BinaryOp::And => x & y,
            BinaryOp::Or => x | y,
            BinaryOp::Xor => x ^ y,
            BinaryOp::AndNot => (!x) & y,
            BinaryOp::Equal(_) => if x == y { mask } else { 0 },
            BinaryOp::GreaterSigned(_) => if sx > sy { mask } else { 0 },
            BinaryOp::MultiplyLow(2) => (sx.wrapping_mul(sy) as u64) & 0xffff,
            BinaryOp::MultiplyLow(4) => (sx.wrapping_mul(sy) as u64) & 0xffff_ffff,
            BinaryOp::MultiplyLow(_) => 0,
            BinaryOp::MinUnsigned(_) => x.min(y),
            BinaryOp::MinSigned(_) => sx.min(sy) as u64 & mask,
            BinaryOp::MaxUnsigned(_) => x.max(y),
            BinaryOp::MaxSigned(_) => sx.max(sy) as u64 & mask,
            BinaryOp::AddSatSigned(_) => sx.saturating_add(sy).clamp(signed_min, signed_max) as u64 & mask,
            BinaryOp::AddSatUnsigned(_) => x.saturating_add(y).min(mask),
            BinaryOp::SubSatSigned(_) => sx.saturating_sub(sy).clamp(signed_min, signed_max) as u64 & mask,
            BinaryOp::SubSatUnsigned(_) => x.saturating_sub(y),
            BinaryOp::AverageUnsigned(_) => (x + y + 1) >> 1,
        };
        put_lane(&mut out, at, lane_bytes, value);
    }
    out
}

fn shift_dwords(src: &[u8; 32], width: usize, amount: u32, arithmetic: bool, left: bool) -> [u8; 32] {
    let mut out = [0u8; 32];
    for at in (0..width).step_by(4) {
        let x = lane(src, at, 4) as u32;
        let value = if amount >= 32 { 
            if arithmetic && !left && (x as i32) < 0 { u32::MAX } else { 0 }
        } else if left {
            x.wrapping_shl(amount)
        } else if arithmetic {
            ((x as i32) >> amount) as u32
        } else {
            x >> amount
        };
        put_lane(&mut out, at, 4, u64::from(value));
    }
    out
}

fn shuffle_bytes(a: &[u8; 32], control: &[u8; 32], width: usize) -> [u8; 32] {
    let mut out = [0u8; 32];
    for at in 0..width {
        let lane_base = (at / 16) * 16;
        let c = control[at];
        out[at] = if c & 0x80 != 0 { 0 } else { a[lane_base + usize::from(c & 0x0f)] };
    }
    out
}

fn shuffle_dwords(a: &[u8; 32], width: usize, imm: u8) -> [u8; 32] {
    let mut out = [0u8; 32];
    for at in (0..width).step_by(16) {
        for dst in 0..4 {
            let src = usize::from((imm >> (dst * 2)) & 3);
            out[at + dst * 4..at + dst * 4 + 4]
                .copy_from_slice(&a[at + src * 4..at + src * 4 + 4]);
        }
    }
    out
}

fn permute2x128(a: &[u8; 32], b: &[u8; 32], imm: u8) -> [u8; 32] {
    let mut out = [0u8; 32];
    for dst in 0..2 {
        let selector = if dst == 0 { imm & 3 } else { (imm >> 4) & 3 };
        let zero = if dst == 0 { imm & 8 != 0 } else { imm & 0x80 != 0 };
        if zero { continue; }
        let src = match selector {
            0 => &a[0..16], 1 => &a[16..32], 2 => &b[0..16], _ => &b[16..32],
        };
        out[dst * 16..dst * 16 + 16].copy_from_slice(src);
    }
    out
}

fn permute_qwords(a: &[u8; 32], imm: u8) -> [u8; 32] {
    let mut out = [0u8; 32];
    for dst in 0..4 {
        let src = usize::from((imm >> (dst * 2)) & 3);
        out[dst * 8..dst * 8 + 8].copy_from_slice(&a[src * 8..src * 8 + 8]);
    }
    out
}

fn permute_dwords(a: &[u8; 32], indices: &[u8; 32]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for dst in 0..8 {
        let src = (lane(indices, dst * 4, 4) as usize) & 7;
        out[dst * 4..dst * 4 + 4].copy_from_slice(&a[src * 4..src * 4 + 4]);
    }
    out
}

fn broadcast_dword(src: &[u8; 32], width: usize) -> [u8; 32] {
    let mut out = [0u8; 32];
    let word = [src[0], src[1], src[2], src[3]];
    for at in (0..width).step_by(4) {
        out[at..at + 4].copy_from_slice(&word);
    }
    out
}


fn abs_lanes(src: &[u8; 32], width: usize, element_bytes: usize) -> [u8; 32] {
    let mut out = [0u8; 32];
    for at in (0..width).step_by(element_bytes) {
        let abs = signed_lane(lane(src, at, element_bytes), element_bytes).unsigned_abs();
        put_lane(&mut out, at, element_bytes, abs);
    }
    out
}

fn unpack_lanes(a: &[u8; 32], b: &[u8; 32], width: usize, element_bytes: usize, high: bool) -> [u8; 32] {
    let mut out = [0u8; 32];
    let per_lane = 16 / element_bytes;
    let first = if high { per_lane / 2 } else { 0 };
    for base in (0..width).step_by(16) {
        for i in 0..per_lane / 2 {
            let src = base + (first + i) * element_bytes;
            let dst = base + 2 * i * element_bytes;
            out[dst..dst + element_bytes].copy_from_slice(&a[src..src + element_bytes]);
            out[dst + element_bytes..dst + 2 * element_bytes].copy_from_slice(&b[src..src + element_bytes]);
        }
    }
    out
}

fn pack_lanes(a: &[u8; 32], b: &[u8; 32], width: usize, source_bytes: usize, dest_bytes: usize, unsigned_output: bool) -> [u8; 32] {
    let mut out = [0u8; 32];
    let elements = 16 / source_bytes;
    let max = if unsigned_output { (1i64 << (dest_bytes * 8)) - 1 } else { (1i64 << (dest_bytes * 8 - 1)) - 1 };
    let min = if unsigned_output { 0 } else { -(1i64 << (dest_bytes * 8 - 1)) };
    for base in (0..width).step_by(16) {
        for (source_index, src) in [a, b].iter().enumerate() {
            for i in 0..elements {
                let value = signed_lane(lane(src, base + i * source_bytes, source_bytes), source_bytes);
                let dst = base + (source_index * elements + i) * dest_bytes;
                put_lane(&mut out, dst, dest_bytes, value.clamp(min, max) as u64);
            }
        }
    }
    out
}

fn madd_words(a: &[u8; 32], b: &[u8; 32], width: usize) -> [u8; 32] {
    let mut out = [0u8; 32];
    for at in (0..width).step_by(4) {
        let sum = signed_lane(lane(a, at, 2), 2).wrapping_mul(signed_lane(lane(b, at, 2), 2))
            .wrapping_add(signed_lane(lane(a, at + 2, 2), 2).wrapping_mul(signed_lane(lane(b, at + 2, 2), 2)));
        put_lane(&mut out, at, 4, sum as u64);
    }
    out
}

fn madd_unsigned_signed_bytes(a: &[u8; 32], b: &[u8; 32], width: usize) -> [u8; 32] {
    let mut out = [0u8; 32];
    for at in (0..width).step_by(2) {
        let sum = i64::from(a[at]) * i64::from(b[at] as i8)
            + i64::from(a[at + 1]) * i64::from(b[at + 1] as i8);
        put_lane(&mut out, at, 2, sum.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as u64);
    }
    out
}

fn sad_bytes(a: &[u8; 32], b: &[u8; 32], width: usize) -> [u8; 32] {
    let mut out = [0u8; 32];
    for at in (0..width).step_by(8) {
        let sum = (0..8).map(|i| u64::from(a[at + i].abs_diff(b[at + i]))).sum();
        put_lane(&mut out, at, 8, sum);
    }
    out
}

fn write_gpr32(ctx: &mut CONTEXT, number: usize, value: u32) -> bool {
    let value = u64::from(value);
    match number {
        0 => ctx.Rax = value, 1 => ctx.Rcx = value, 2 => ctx.Rdx = value, 3 => ctx.Rbx = value,
        4 => ctx.Rsp = value, 5 => ctx.Rbp = value, 6 => ctx.Rsi = value, 7 => ctx.Rdi = value,
        8 => ctx.R8 = value, 9 => ctx.R9 = value, 10 => ctx.R10 = value, 11 => ctx.R11 = value,
        12 => ctx.R12 = value, 13 => ctx.R13 = value, 14 => ctx.R14 = value, 15 => ctx.R15 = value,
        _ => return false,
    }
    true
}


#[derive(Clone, Copy)]
enum ShiftKind { Left, RightLogical, RightArithmetic }

fn shift_elements(src: &[u8; 32], width: usize, element_bytes: usize, amount: u64, kind: ShiftKind) -> [u8; 32] {
    let mut out = [0u8; 32];
    let bits = element_bytes * 8;
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    for at in (0..width).step_by(element_bytes) {
        let value = lane(src, at, element_bytes);
        let shifted = if amount >= bits as u64 {
            match kind {
                ShiftKind::Left | ShiftKind::RightLogical => 0,
                ShiftKind::RightArithmetic if signed_lane(value, element_bytes) < 0 => mask,
                ShiftKind::RightArithmetic => 0,
            }
        } else {
            match kind {
                ShiftKind::Left => value.wrapping_shl(amount as u32) & mask,
                ShiftKind::RightLogical => value >> amount,
                ShiftKind::RightArithmetic => (signed_lane(value, element_bytes) >> amount) as u64 & mask,
            }
        };
        put_lane(&mut out, at, element_bytes, shifted);
    }
    out
}

fn shift_variable(src: &[u8; 32], counts: &[u8; 32], width: usize, element_bytes: usize, kind: ShiftKind) -> [u8; 32] {
    let mut out = [0u8; 32];
    let bits = element_bytes * 8;
    for at in (0..width).step_by(element_bytes) {
        let amount = lane(counts, at, element_bytes);
        let value = lane(src, at, element_bytes);
        let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        let shifted = if amount >= bits as u64 {
            match kind {
                ShiftKind::Left | ShiftKind::RightLogical => 0,
                ShiftKind::RightArithmetic if signed_lane(value, element_bytes) < 0 => mask,
                ShiftKind::RightArithmetic => 0,
            }
        } else {
            match kind {
                ShiftKind::Left => value.wrapping_shl(amount as u32) & mask,
                ShiftKind::RightLogical => value >> amount,
                ShiftKind::RightArithmetic => (signed_lane(value, element_bytes) >> amount) as u64 & mask,
            }
        };
        put_lane(&mut out, at, element_bytes, shifted);
    }
    out
}

fn shift_bytes(src: &[u8; 32], width: usize, amount: u8, left: bool) -> [u8; 32] {
    let mut out = [0u8; 32];
    if amount >= 16 { return out; }
    for base in (0..width).step_by(16) {
        if left {
            out[base + amount as usize..base + 16]
                .copy_from_slice(&src[base..base + 16 - amount as usize]);
        } else {
            out[base..base + 16 - amount as usize]
                .copy_from_slice(&src[base + amount as usize..base + 16]);
        }
    }
    out
}

fn broadcast_elements(src: &[u8; 32], width: usize, element_bytes: usize) -> [u8; 32] {
    let mut out = [0u8; 32];
    for at in (0..width).step_by(element_bytes) {
        out[at..at + element_bytes].copy_from_slice(&src[..element_bytes]);
    }
    out
}

fn shuffle_words(src: &[u8; 32], width: usize, imm: u8, high: bool) -> [u8; 32] {
    let mut out = *src;
    for base in (0..width).step_by(16) {
        let word_base = if high { 4 } else { 0 };
        for i in 0..4 {
            let from = word_base + usize::from((imm >> (i * 2)) & 3);
            let dst = base + (word_base + i) * 2;
            let src_at = base + from * 2;
            out[dst..dst + 2].copy_from_slice(&src[src_at..src_at + 2]);
        }
    }
    out
}

fn blend_dwords(a: &[u8; 32], b: &[u8; 32], width: usize, imm: u8) -> [u8; 32] {
    let mut out = [0u8; 32];
    for i in 0..width / 4 {
        let src = if (imm >> i) & 1 != 0 { b } else { a };
        out[i * 4..i * 4 + 4].copy_from_slice(&src[i * 4..i * 4 + 4]);
    }
    out
}

fn blend_bytes(a: &[u8; 32], b: &[u8; 32], mask: &[u8; 32], width: usize) -> [u8; 32] {
    let mut out = [0u8; 32];
    for i in 0..width {
        out[i] = if mask[i] & 0x80 != 0 { b[i] } else { a[i] };
    }
    out
}


fn multiply_words(a: &[u8; 32], b: &[u8; 32], width: usize, mode: u8) -> [u8; 32] {
    let mut out = [0u8; 32];
    for at in (0..width).step_by(2) {
        let x = lane(a, at, 2);
        let y = lane(b, at, 2);
        let value = match mode {
            0 => ((signed_lane(x, 2).wrapping_mul(signed_lane(y, 2)) >> 16) as u64) & 0xffff,
            1 => ((x * y) >> 16) & 0xffff,
            _ => (((signed_lane(x, 2).wrapping_mul(signed_lane(y, 2)).wrapping_add(0x4000)) >> 15) as u64) & 0xffff,
        };
        put_lane(&mut out, at, 2, value);
    }
    out
}

fn multiply_even_dwords(a: &[u8; 32], b: &[u8; 32], width: usize, signed: bool) -> [u8; 32] {
    let mut out = [0u8; 32];
    for at in (0..width).step_by(8) {
        let x = lane(a, at, 4);
        let y = lane(b, at, 4);
        let value = if signed {
            signed_lane(x, 4).wrapping_mul(signed_lane(y, 4)) as u64
        } else {
            (x as u32 as u64) * (y as u32 as u64)
        };
        put_lane(&mut out, at, 8, value);
    }
    out
}

fn sign_lanes(a: &[u8; 32], signs: &[u8; 32], width: usize, element_bytes: usize) -> [u8; 32] {
    let mut out = [0u8; 32];
    let mask = if element_bytes == 8 { u64::MAX } else { (1u64 << (element_bytes * 8)) - 1 };
    for at in (0..width).step_by(element_bytes) {
        let value = lane(a, at, element_bytes);
        let sign = signed_lane(lane(signs, at, element_bytes), element_bytes);
        let result = if sign < 0 { value.wrapping_neg() & mask } else if sign == 0 { 0 } else { value };
        put_lane(&mut out, at, element_bytes, result);
    }
    out
}

fn horizontal_add_sub(a: &[u8; 32], b: &[u8; 32], width: usize, element_bytes: usize, subtract: bool, saturate: bool) -> [u8; 32] {
    let mut out = [0u8; 32];
    let per_lane = 16 / element_bytes;
    let elems_out = per_lane / 2;
    for base in (0..width).step_by(16) {
        for (source_index, src) in [a, b].iter().enumerate() {
            for i in 0..elems_out {
                let x = signed_lane(lane(src, base + (i * 2) * element_bytes, element_bytes), element_bytes);
                let y = signed_lane(lane(src, base + (i * 2 + 1) * element_bytes, element_bytes), element_bytes);
                let mut value = if subtract { x.wrapping_sub(y) } else { x.wrapping_add(y) };
                if saturate {
                    let bits = element_bytes * 8;
                    let min = -(1i64 << (bits - 1));
                    let max = (1i64 << (bits - 1)) - 1;
                    value = value.clamp(min, max);
                }
                let dst = base + (source_index * elems_out + i) * element_bytes;
                put_lane(&mut out, dst, element_bytes, value as u64);
            }
        }
    }
    out
}

fn extend_lanes(src: &[u8; 32], width: usize, src_bytes: usize, dst_bytes: usize, signed: bool) -> [u8; 32] {
    let mut out = [0u8; 32];
    for i in 0..width / dst_bytes {
        let value = lane(src, i * src_bytes, src_bytes);
        let extended = if signed { signed_lane(value, src_bytes) as u64 } else { value };
        put_lane(&mut out, i * dst_bytes, dst_bytes, extended);
    }
    out
}

fn half_to_f32(bits: u16) -> u32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1f;
    let frac = u32::from(bits & 0x03ff);
    match exp {
        0 if frac == 0 => sign,
        0 => {
            let mut f = frac;
            let mut e = -14i32;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3ff;
            sign | (((e + 127) as u32) << 23) | (f << 13)
        }
        31 => sign | 0x7f80_0000 | (frac << 13),
        _ => sign | (u32::from(exp + 112) << 23) | (frac << 13),
    }
}

fn round_increment(sign: bool, mode: u8, retained: u32, discarded: u32, halfway: u32) -> bool {
    if discarded == 0 { return false; }
    match mode & 3 {
        0 => discarded > halfway || (discarded == halfway && retained & 1 != 0),
        1 => sign,
        2 => !sign,
        _ => false,
    }
}

fn f32_to_half(bits: u32, mode: u8) -> u16 {
    let sign = ((bits >> 16) & 0x8000) as u16;
    let negative = sign != 0;
    let exp32 = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp32 == 255 {
        if frac == 0 { return sign | 0x7c00; }
        let payload = (frac >> 13) as u16;
        return sign | 0x7c00 | payload.max(1) | 0x0200;
    }
    if exp32 == 0 && frac == 0 { return sign; }

    let unbiased = if exp32 == 0 { -126 } else { exp32 - 127 };
    let significand = if exp32 == 0 { frac } else { frac | 0x80_0000 };
    if unbiased > 15 {
        return match mode & 3 {
            1 if !negative => sign | 0x7bff,
            2 if negative => sign | 0x7bff,
            3 => sign | 0x7bff,
            _ => sign | 0x7c00,
        };
    }

    if unbiased >= -14 {
        let half_exp = (unbiased + 15) as u16;
        let retained = significand >> 13;
        let discarded = significand & 0x1fff;
        let mut rounded = retained + u32::from(round_increment(negative, mode, retained, discarded, 0x1000));
        let mut out_exp = half_exp;
        if rounded >= 0x800 {
            rounded = 0x400;
            out_exp += 1;
        }
        if out_exp >= 31 {
            return match mode & 3 {
                1 if !negative => sign | 0x7bff,
                2 if negative => sign | 0x7bff,
                3 => sign | 0x7bff,
                _ => sign | 0x7c00,
            };
        }
        sign | (out_exp << 10) | ((rounded as u16) & 0x03ff)
    } else {
        let shift = (-(unbiased + 1)).clamp(14, 31) as u32;
        let retained = significand >> shift;
        let discarded_mask = (1u32 << shift) - 1;
        let discarded = significand & discarded_mask;
        let halfway = 1u32 << (shift - 1);
        let rounded = retained + u32::from(round_increment(negative, mode, retained, discarded, halfway));
        if rounded >= 0x400 { sign | 0x0400 } else { sign | rounded as u16 }
    }
}

fn emulate_f16c(ctx: &mut CONTEXT, ins: &iced_x86::Instruction) -> bool {
    match ins.mnemonic() {
        Mnemonic::Vcvtph2ps => {
            let dst = ins.op0_register();
            let width = if dst.is_ymm() { 32 } else if dst.is_xmm() { 16 } else { return false };
            let count = width / 4;
            let source_bytes = count * 2;
            let Some(src) = read_vector_operand(ctx, ins, 1, source_bytes) else { return false };
            let mut out = [0u8; 32];
            for i in 0..count {
                let h = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
                out[i * 4..i * 4 + 4].copy_from_slice(&half_to_f32(h).to_le_bytes());
            }
            write_vec_reg(ctx, dst.number() as usize, &out, width)
        }
        Mnemonic::Vcvtps2ph => {
            let src_reg = ins.op_register(1);
            let width = if src_reg.is_ymm() { 32 } else if src_reg.is_xmm() { 16 } else { return false };
            let count = width / 4;
            let Some(src) = read_vector_operand(ctx, ins, 1, width) else { return false };
            let mut mode = ins.immediate8();
            if mode & 4 != 0 {
                mode = ((ctx.MxCsr >> 13) & 3) as u8;
            }
            let mut out = [0u8; 32];
            for i in 0..count {
                let f = u32::from_le_bytes(src[i * 4..i * 4 + 4].try_into().unwrap());
                out[i * 2..i * 2 + 2].copy_from_slice(&f32_to_half(f, mode).to_le_bytes());
            }
            let out_bytes = count * 2;
            match ins.op_kind(0) {
                OpKind::Memory => {
                    let Some(address) = memory_address(ctx, ins) else { return false };
                    write_memory(ctx, address, &out[..out_bytes])
                }
                OpKind::Register => {
                    let dst = ins.op_register(0);
                    dst.is_xmm() && write_vec_reg(ctx, dst.number() as usize, &out, 16)
                }
                _ => false,
            }
        }
        _ => false,
    }
}



fn align_right_bytes(a: &[u8; 32], b: &[u8; 32], width: usize, amount: u8) -> [u8; 32] {
    let mut out = [0u8; 32];
    for base in (0..width).step_by(16) {
        for i in 0..16 {
            let source = i + usize::from(amount);
            out[base + i] = if source < 16 {
                b[base + source]
            } else if source < 32 {
                a[base + source - 16]
            } else {
                0
            };
        }
    }
    out
}

fn emulate_maskmov(ctx: &mut CONTEXT, ins: &iced_x86::Instruction) -> bool {
    let element_bytes = if ins.mnemonic() == Mnemonic::Vpmaskmovq { 8 } else { 4 };
    if ins.op_kind(0) == OpKind::Memory {
        // Store encoding is mem, mask, data (the load form is dst, mask, mem).
        let data_reg = ins.op_register(2);
        if !(data_reg.is_xmm() || data_reg.is_ymm()) { return false; }
        let width = if data_reg.is_ymm() { 32 } else { 16 };
        let Some(data) = read_vector_operand(ctx, ins, 2, width) else { return false };
        let Some(mask) = read_vector_operand(ctx, ins, 1, width) else { return false };
        let Some(base) = memory_address(ctx, ins) else { return false };
        // Probe all active lanes before committing stores to avoid partial writes.
        for at in (0..width).step_by(element_bytes) {
            let lane_mask = lane(&mask, at, element_bytes);
            if lane_mask >> (element_bytes * 8 - 1) != 0 {
                let address = base.wrapping_add(at as u64);
                let mut probe = [0u8; 8];
                if !read_memory(ctx, address, &mut probe[..element_bytes]) {
                    // The destination may be write-only; the actual store below
                    // is the authoritative access check.
                    let mut byte = [0u8; 1];
                    if !read_memory(ctx, address, &mut byte) { return false; }
                }
            }
        }
        for at in (0..width).step_by(element_bytes) {
            let lane_mask = lane(&mask, at, element_bytes);
            if lane_mask >> (element_bytes * 8 - 1) != 0 {
                let address = base.wrapping_add(at as u64);
                if !write_memory(ctx, address, &data[at..at + element_bytes]) { return false; }
            }
        }
        true
    } else {
        let dst = ins.op0_register();
        if !(dst.is_xmm() || dst.is_ymm()) { return false; }
        let width = if dst.is_ymm() { 32 } else { 16 };
        let Some(mask) = read_vector_operand(ctx, ins, 1, width) else { return false };
        let Some(address) = memory_address(ctx, ins) else { return false };
        let mut out = [0u8; 32];
        for at in (0..width).step_by(element_bytes) {
            let lane_mask = lane(&mask, at, element_bytes);
            if lane_mask >> (element_bytes * 8 - 1) != 0 {
                let mut bytes = [0u8; 8];
                if !read_memory(ctx, address.wrapping_add(at as u64), &mut bytes[..element_bytes]) {
                    return false;
                }
                out[at..at + element_bytes].copy_from_slice(&bytes[..element_bytes]);
            }
        }
        write_vec_reg(ctx, dst.number() as usize, &out, width)
    }
}

fn emulate_gather(ctx: &mut CONTEXT, ins: &iced_x86::Instruction) -> bool {
    let dst = ins.op0_register();
    let width = if dst.is_ymm() { 32 } else if dst.is_xmm() { 16 } else { return false };
    let mnemonic = ins.mnemonic();
    let (element_bytes, index_bytes) = match mnemonic {
        Mnemonic::Vpgatherdd | Mnemonic::Vgatherdps => (4, 4),
        Mnemonic::Vpgatherdq | Mnemonic::Vgatherdpd => (8, 4),
        Mnemonic::Vpgatherqd | Mnemonic::Vgatherqps => (4, 8),
        Mnemonic::Vpgatherqq | Mnemonic::Vgatherqpd => (8, 8),
        _ => return false,
    };
    let mask_reg = ins.op_register(2);
    if !(mask_reg.is_xmm() || mask_reg.is_ymm())
        || mask_reg.number() == dst.number()
        || ins.op_kind(1) != OpKind::Memory
        || ins.memory_segment() == Register::FS
        || ins.memory_segment() == Register::GS
    {
        return false;
    }
    let index_reg = ins.memory_index();
    if !(index_reg.is_xmm() || index_reg.is_ymm()) {
        return false;
    }
    let elements = width / element_bytes;
    let index_width = elements * index_bytes;
    if index_width > 32 || (index_width == 32 && !index_reg.is_ymm()) {
        return false;
    }
    let Some(mut destination) = read_vec_reg(ctx, dst.number() as usize, width) else { return false };
    let Some(mut mask) = read_vector_operand(ctx, ins, 2, width) else { return false };
    let Some(indices) = read_vec_reg(ctx, index_reg.number() as usize, index_width) else { return false };

    let base_reg = ins.memory_base();
    let base = if base_reg == Register::None {
        0
    } else if base_reg.is_gpr64() || base_reg.is_gpr32() {
        let Some(value) = gpr(ctx, base_reg.number()) else { return false };
        if base_reg.is_gpr32() { value & 0xffff_ffff } else { value }
    } else {
        return false;
    };
    let displacement = ins.memory_displacement64();
    let scale = u64::from(ins.memory_index_scale());

    // Read all active lanes before committing either destination or mask.
    // If a lane is inaccessible, leave the original instruction unhandled;
    // this avoids committing a fabricated partially gathered result.
    for i in 0..elements {
        let mask_at = i * element_bytes;
        let mask_value = lane(&mask, mask_at, element_bytes);
        if mask_value >> (element_bytes * 8 - 1) == 0 {
            continue;
        }
        let index = signed_lane(lane(&indices, i * index_bytes, index_bytes), index_bytes);
        let address = base
            .wrapping_add((index as u64).wrapping_mul(scale))
            .wrapping_add(displacement);
        let mut bytes = [0u8; 8];
        if !read_memory(ctx, address, &mut bytes[..element_bytes]) {
            return false;
        }
        destination[mask_at..mask_at + element_bytes]
            .copy_from_slice(&bytes[..element_bytes]);
        put_lane(&mut mask, mask_at, element_bytes, 0);
    }

    if !write_vec_reg(ctx, dst.number() as usize, &destination, width) {
        return false;
    }
    write_vec_reg(ctx, mask_reg.number() as usize, &mask, width)
}

fn emulate_integer(ctx: &mut CONTEXT, ins: &iced_x86::Instruction) -> bool {
    if ins.mnemonic() == Mnemonic::Vextracti128 {
        let Some(src) = read_vector_operand(ctx, ins, 1, 32) else { return false };
        let lane_index = usize::from(ins.immediate8() & 1);
        let mut out = [0u8; 32];
        out[..16].copy_from_slice(&src[lane_index * 16..lane_index * 16 + 16]);
        return match ins.op_kind(0) {
            OpKind::Register => {
                let dst = ins.op_register(0);
                dst.is_xmm() && write_vec_reg(ctx, dst.number() as usize, &out, 16)
            }
            OpKind::Memory => {
                let Some(address) = memory_address(ctx, ins) else { return false };
                write_memory(ctx, address, &out[..16])
            }
            _ => false,
        };
    }
    if matches!(ins.mnemonic(), Mnemonic::Vpmaskmovd | Mnemonic::Vpmaskmovq) {
        return emulate_maskmov(ctx, ins);
    }
    if matches!(ins.mnemonic(),
        Mnemonic::Vpgatherdd | Mnemonic::Vpgatherdq | Mnemonic::Vpgatherqd | Mnemonic::Vpgatherqq
        | Mnemonic::Vgatherdps | Mnemonic::Vgatherdpd | Mnemonic::Vgatherqps | Mnemonic::Vgatherqpd
    ) {
        return emulate_gather(ctx, ins);
    }
    if ins.mnemonic() == Mnemonic::Vpmovmskb {
        let src_reg = ins.op_register(1);
        let width = if src_reg.is_ymm() { 32 } else if src_reg.is_xmm() { 16 } else { return false };
        let Some(src) = read_vector_operand(ctx, ins, 1, width) else { return false };
        let mut mask = 0u32;
        for i in 0..width { mask |= u32::from(src[i] >> 7) << i; }
        let dst = ins.op0_register();
        return dst.is_gpr32() && write_gpr32(ctx, dst.number() as usize, mask);
    }
    let dst = ins.op0_register();
    if !dst.is_xmm() && !dst.is_ymm() { return false; }
    let width = if dst.is_ymm() { 32 } else { 16 };
    let Some(kind) = binary_kind(ins.mnemonic()) else {
        return match ins.mnemonic() {
            Mnemonic::Vpsllw | Mnemonic::Vpsrlw | Mnemonic::Vpsraw
            | Mnemonic::Vpslld | Mnemonic::Vpsrld | Mnemonic::Vpsrad
            | Mnemonic::Vpsllq | Mnemonic::Vpsrlq => {
                let elem = match ins.mnemonic() {
                    Mnemonic::Vpsllw | Mnemonic::Vpsrlw | Mnemonic::Vpsraw => 2,
                    Mnemonic::Vpsllq | Mnemonic::Vpsrlq => 8,
                    _ => 4,
                };
                let kind = match ins.mnemonic() {
                    Mnemonic::Vpslld | Mnemonic::Vpsllw | Mnemonic::Vpsllq => ShiftKind::Left,
                    Mnemonic::Vpsrad | Mnemonic::Vpsraw => ShiftKind::RightArithmetic,
                    _ => ShiftKind::RightLogical,
                };
                let Some(a) = read_vector_operand(ctx, ins, 1, width) else { return false };
                let amount = if matches!(ins.op2_kind(), OpKind::Immediate8 | OpKind::Immediate8_2nd) {
                    u64::from(ins.immediate8())
                } else {
                    let Some(b) = read_vector_operand(ctx, ins, 2, 16) else { return false };
                    lane(&b, 0, 8)
                };
                let out = shift_elements(&a, width, elem, amount, kind);
                write_vec_reg(ctx, dst.number() as usize, &out, width)
            }
            Mnemonic::Vpsllvd | Mnemonic::Vpsrlvd | Mnemonic::Vpsravd
            | Mnemonic::Vpsllvq | Mnemonic::Vpsrlvq => {
                let elem = match ins.mnemonic() {
                    Mnemonic::Vpsllvq | Mnemonic::Vpsrlvq => 8,
                    _ => 4,
                };
                let kind = match ins.mnemonic() {
                    Mnemonic::Vpsllvd | Mnemonic::Vpsllvq => ShiftKind::Left,
                    Mnemonic::Vpsravd => ShiftKind::RightArithmetic,
                    _ => ShiftKind::RightLogical,
                };
                let Some(a) = read_vector_operand(ctx, ins, 1, width) else { return false };
                let Some(b) = read_vector_operand(ctx, ins, 2, width) else { return false };
                let out = shift_variable(&a, &b, width, elem, kind);
                write_vec_reg(ctx, dst.number() as usize, &out, width)
            }
            Mnemonic::Vpslldq | Mnemonic::Vpsrldq => {
                let Some(a) = read_vector_operand(ctx, ins, 1, width) else { return false };
                let out = shift_bytes(&a, width, ins.immediate8(), ins.mnemonic() == Mnemonic::Vpslldq);
                write_vec_reg(ctx, dst.number() as usize, &out, width)
            }
            Mnemonic::Vpmulhw | Mnemonic::Vpmulhuw | Mnemonic::Vpmulhrsw => {
                let Some(a) = read_vector_operand(ctx, ins, 1, width) else { return false };
                let Some(b) = read_vector_operand(ctx, ins, 2, width) else { return false };
                let mode = match ins.mnemonic() { Mnemonic::Vpmulhw => 0, Mnemonic::Vpmulhuw => 1, _ => 2 };
                let out = multiply_words(&a, &b, width, mode);
                write_vec_reg(ctx, dst.number() as usize, &out, width)
            }
            Mnemonic::Vpmuldq | Mnemonic::Vpmuludq => {
                let Some(a) = read_vector_operand(ctx, ins, 1, width) else { return false };
                let Some(b) = read_vector_operand(ctx, ins, 2, width) else { return false };
                let out = multiply_even_dwords(&a, &b, width, ins.mnemonic() == Mnemonic::Vpmuldq);
                write_vec_reg(ctx, dst.number() as usize, &out, width)
            }
            Mnemonic::Vpsignb | Mnemonic::Vpsignw | Mnemonic::Vpsignd => {
                let elem = match ins.mnemonic() { Mnemonic::Vpsignb => 1, Mnemonic::Vpsignw => 2, _ => 4 };
                let Some(a) = read_vector_operand(ctx, ins, 1, width) else { return false };
                let Some(b) = read_vector_operand(ctx, ins, 2, width) else { return false };
                let out = sign_lanes(&a, &b, width, elem);
                write_vec_reg(ctx, dst.number() as usize, &out, width)
            }
            Mnemonic::Vphaddw | Mnemonic::Vphaddd | Mnemonic::Vphaddsw
            | Mnemonic::Vphsubw | Mnemonic::Vphsubd | Mnemonic::Vphsubsw => {
                let (elem, subtract, saturate) = match ins.mnemonic() {
                    Mnemonic::Vphaddw => (2, false, false), Mnemonic::Vphaddd => (4, false, false),
                    Mnemonic::Vphaddsw => (2, false, true), Mnemonic::Vphsubw => (2, true, false),
                    Mnemonic::Vphsubd => (4, true, false), _ => (2, true, true),
                };
                let Some(a) = read_vector_operand(ctx, ins, 1, width) else { return false };
                let Some(b) = read_vector_operand(ctx, ins, 2, width) else { return false };
                let out = horizontal_add_sub(&a, &b, width, elem, subtract, saturate);
                write_vec_reg(ctx, dst.number() as usize, &out, width)
            }
            Mnemonic::Vpmovsxbw | Mnemonic::Vpmovsxbd | Mnemonic::Vpmovsxbq
            | Mnemonic::Vpmovsxwd | Mnemonic::Vpmovsxwq | Mnemonic::Vpmovsxdq
            | Mnemonic::Vpmovzxbw | Mnemonic::Vpmovzxbd | Mnemonic::Vpmovzxbq
            | Mnemonic::Vpmovzxwd | Mnemonic::Vpmovzxwq | Mnemonic::Vpmovzxdq => {
                let (src_bytes, dst_bytes, signed) = match ins.mnemonic() {
                    Mnemonic::Vpmovsxbw => (1, 2, true), Mnemonic::Vpmovsxbd => (1, 4, true),
                    Mnemonic::Vpmovsxbq => (1, 8, true), Mnemonic::Vpmovsxwd => (2, 4, true),
                    Mnemonic::Vpmovsxwq => (2, 8, true), Mnemonic::Vpmovsxdq => (4, 8, true),
                    Mnemonic::Vpmovzxbw => (1, 2, false), Mnemonic::Vpmovzxbd => (1, 4, false),
                    Mnemonic::Vpmovzxbq => (1, 8, false), Mnemonic::Vpmovzxwd => (2, 4, false),
                    Mnemonic::Vpmovzxwq => (2, 8, false), _ => (4, 8, false),
                };
                let source_width = (width / dst_bytes) * src_bytes;
                let Some(a) = read_vector_operand(ctx, ins, 1, source_width) else { return false };
                let out = extend_lanes(&a, width, src_bytes, dst_bytes, signed);
                write_vec_reg(ctx, dst.number() as usize, &out, width)
            }
            Mnemonic::Vpshufb => {
                let Some(a) = read_vector_operand(ctx, ins, 1, width) else { return false };
                let Some(b) = read_vector_operand(ctx, ins, 2, width) else { return false };
                let out = shuffle_bytes(&a, &b, width);
                write_vec_reg(ctx, dst.number() as usize, &out, width)
            }
            Mnemonic::Vpshufd => {
                let Some(a) = read_vector_operand(ctx, ins, 1, width) else { return false };
                let out = shuffle_dwords(&a, width, ins.immediate8());
                write_vec_reg(ctx, dst.number() as usize, &out, width)
            }
            Mnemonic::Vperm2i128 if width == 32 => {
                let Some(a) = read_vector_operand(ctx, ins, 1, 32) else { return false };
                let Some(b) = read_vector_operand(ctx, ins, 2, 32) else { return false };
                let out = permute2x128(&a, &b, ins.immediate8());
                write_vec_reg(ctx, dst.number() as usize, &out, 32)
            }
            Mnemonic::Vinserti128 if width == 32 => {
                let Some(mut a) = read_vector_operand(ctx, ins, 1, 32) else { return false };
                let Some(b) = read_vector_operand(ctx, ins, 2, 16) else { return false };
                let lane_index = usize::from(ins.immediate8() & 1);
                a[lane_index * 16..lane_index * 16 + 16].copy_from_slice(&b[..16]);
                write_vec_reg(ctx, dst.number() as usize, &a, 32)
            }
            Mnemonic::Vpblendw => {
                let Some(a) = read_vector_operand(ctx, ins, 1, width) else { return false };
                let Some(b) = read_vector_operand(ctx, ins, 2, width) else { return false };
                let mut out = [0u8; 32];
                let control = ins.immediate8();
                for i in 0..width / 2 {
                    let src = if (control >> (i % 8)) & 1 != 0 { &b } else { &a };
                    out[i * 2..i * 2 + 2].copy_from_slice(&src[i * 2..i * 2 + 2]);
                }
                write_vec_reg(ctx, dst.number() as usize, &out, width)
            }
            Mnemonic::Vpermpd if width == 32 => {
                let Some(a) = read_vector_operand(ctx, ins, 1, 32) else { return false };
                let out = permute_qwords(&a, ins.immediate8());
                write_vec_reg(ctx, dst.number() as usize, &out, 32)
            }
            Mnemonic::Vpermps if width == 32 => {
                let Some(indices) = read_vector_operand(ctx, ins, 1, 32) else { return false };
                let Some(data) = read_vector_operand(ctx, ins, 2, 32) else { return false };
                let out = permute_dwords(&data, &indices);
                write_vec_reg(ctx, dst.number() as usize, &out, 32)
            }
            Mnemonic::Vpalignr => {
                let Some(a) = read_vector_operand(ctx, ins, 1, width) else { return false };
                let Some(b) = read_vector_operand(ctx, ins, 2, width) else { return false };
                let out = align_right_bytes(&a, &b, width, ins.immediate8());
                write_vec_reg(ctx, dst.number() as usize, &out, width)
            }
            Mnemonic::Vpermq if width == 32 => {
                let Some(a) = read_vector_operand(ctx, ins, 1, 32) else { return false };
                let out = permute_qwords(&a, ins.immediate8());
                write_vec_reg(ctx, dst.number() as usize, &out, 32)
            }
            Mnemonic::Vpermd if width == 32 => {
                let Some(a) = read_vector_operand(ctx, ins, 1, 32) else { return false };
                let Some(b) = read_vector_operand(ctx, ins, 2, 32) else { return false };
                // VPERMD uses operand 1 as indices and operand 2 as data.
                let out = permute_dwords(&b, &a);
                write_vec_reg(ctx, dst.number() as usize, &out, 32)
            }
            Mnemonic::Vpbroadcastb | Mnemonic::Vpbroadcastw | Mnemonic::Vpbroadcastd | Mnemonic::Vpbroadcastq => {
                let elem = match ins.mnemonic() {
                    Mnemonic::Vpbroadcastb => 1, Mnemonic::Vpbroadcastw => 2,
                    Mnemonic::Vpbroadcastd => 4, _ => 8,
                };
                let mut src = [0u8; 32];
                if ins.op_kind(1) == OpKind::Memory {
                    let Some(address) = memory_address(ctx, ins) else { return false };
                    if !read_memory(ctx, address, &mut src[..elem]) { return false; }
                } else {
                    let Some(v) = read_vector_operand(ctx, ins, 1, 16) else { return false };
                    src = v;
                }
                let out = broadcast_elements(&src, width, elem);
                write_vec_reg(ctx, dst.number() as usize, &out, width)
            }
            Mnemonic::Vpshufhw | Mnemonic::Vpshuflw => {
                let Some(a) = read_vector_operand(ctx, ins, 1, width) else { return false };
                let out = shuffle_words(&a, width, ins.immediate8(), ins.mnemonic() == Mnemonic::Vpshufhw);
                write_vec_reg(ctx, dst.number() as usize, &out, width)
            }
            Mnemonic::Vpblendd => {
                let Some(a) = read_vector_operand(ctx, ins, 1, width) else { return false };
                let Some(b) = read_vector_operand(ctx, ins, 2, width) else { return false };
                let out = blend_dwords(&a, &b, width, ins.immediate8());
                write_vec_reg(ctx, dst.number() as usize, &out, width)
            }
            Mnemonic::Vpblendvb => {
                let Some(a) = read_vector_operand(ctx, ins, 1, width) else { return false };
                let Some(b) = read_vector_operand(ctx, ins, 2, width) else { return false };
                let Some(mask) = read_vector_operand(ctx, ins, 3, width) else { return false };
                let out = blend_bytes(&a, &b, &mask, width);
                write_vec_reg(ctx, dst.number() as usize, &out, width)
            }
            Mnemonic::Vpabsb | Mnemonic::Vpabsw | Mnemonic::Vpabsd => {
                let elem = match ins.mnemonic() { Mnemonic::Vpabsb => 1, Mnemonic::Vpabsw => 2, _ => 4 };
                let Some(a) = read_vector_operand(ctx, ins, 1, width) else { return false };
                let out = abs_lanes(&a, width, elem);
                write_vec_reg(ctx, dst.number() as usize, &out, width)
            }
            Mnemonic::Vpmaddwd | Mnemonic::Vpmaddubsw | Mnemonic::Vpsadbw => {
                let Some(a) = read_vector_operand(ctx, ins, 1, width) else { return false };
                let Some(b) = read_vector_operand(ctx, ins, 2, width) else { return false };
                let out = match ins.mnemonic() {
                    Mnemonic::Vpmaddwd => madd_words(&a, &b, width),
                    Mnemonic::Vpmaddubsw => madd_unsigned_signed_bytes(&a, &b, width),
                    _ => sad_bytes(&a, &b, width),
                };
                write_vec_reg(ctx, dst.number() as usize, &out, width)
            }
            Mnemonic::Vpunpcklbw | Mnemonic::Vpunpcklwd | Mnemonic::Vpunpckldq | Mnemonic::Vpunpcklqdq
            | Mnemonic::Vpunpckhbw | Mnemonic::Vpunpckhwd | Mnemonic::Vpunpckhdq | Mnemonic::Vpunpckhqdq => {
                let (elem, high) = match ins.mnemonic() {
                    Mnemonic::Vpunpcklbw => (1, false), Mnemonic::Vpunpcklwd => (2, false),
                    Mnemonic::Vpunpckldq => (4, false), Mnemonic::Vpunpcklqdq => (8, false),
                    Mnemonic::Vpunpckhbw => (1, true), Mnemonic::Vpunpckhwd => (2, true),
                    Mnemonic::Vpunpckhdq => (4, true), _ => (8, true),
                };
                let Some(a) = read_vector_operand(ctx, ins, 1, width) else { return false };
                let Some(b) = read_vector_operand(ctx, ins, 2, width) else { return false };
                let out = unpack_lanes(&a, &b, width, elem, high);
                write_vec_reg(ctx, dst.number() as usize, &out, width)
            }
            Mnemonic::Vpacksswb | Mnemonic::Vpackssdw | Mnemonic::Vpackuswb | Mnemonic::Vpackusdw => {
                let (src_bytes, dst_bytes, unsigned) = match ins.mnemonic() {
                    Mnemonic::Vpacksswb => (2, 1, false), Mnemonic::Vpackssdw => (4, 2, false),
                    Mnemonic::Vpackuswb => (2, 1, true), _ => (4, 2, true),
                };
                let Some(a) = read_vector_operand(ctx, ins, 1, width) else { return false };
                let Some(b) = read_vector_operand(ctx, ins, 2, width) else { return false };
                let out = pack_lanes(&a, &b, width, src_bytes, dst_bytes, unsigned);
                write_vec_reg(ctx, dst.number() as usize, &out, width)
            }
            _ => false,
        };
    };
    let Some(a) = read_vector_operand(ctx, ins, 1, width) else { return false };
    let Some(b) = read_vector_operand(ctx, ins, 2, width) else { return false };
    let out = do_binary(&a, &b, width, kind);
    write_vec_reg(ctx, dst.number() as usize, &out, width)
}

/// Emulates one unsupported AVX2/F16C instruction. Returns true only when
/// every required operand and state area was available and the context was
/// updated. Unknown instructions continue to the ordinary crash reporter.
pub(crate) unsafe fn emulate(ctx: &mut CONTEXT) -> bool {
    let rip = ctx.Rip;
    let room = (PAGE_SIZE - (rip & (PAGE_SIZE - 1))).min(15) as usize;
    if room == 0 { return false; }
    let mut bytes = [0u8; 15];
    // SAFETY: the processor fetched the instruction's first byte from this page;
    // read no farther than the end of that page.
    unsafe { std::ptr::copy_nonoverlapping(rip as *const u8, bytes.as_mut_ptr(), room) };
    let mut decoder = Decoder::with_ip(64, &bytes[..room], rip, DecoderOptions::NONE);
    let ins = decoder.decode();
    if decoder.last_error() != DecoderError::None || ins.is_invalid() {
        return false;
    }
    let handled = match ins.mnemonic() {
        Mnemonic::Vcvtph2ps | Mnemonic::Vcvtps2ph => emulate_f16c(ctx, &ins),
        _ => emulate_integer(ctx, &ins),
    };
    if handled {
        ctx.Rip = ins.next_ip();
    }
    handled
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_round_trip_representable_values() {
        for (half, single) in [
            (0x0000, 0x0000_0000), (0x8000, 0x8000_0000),
            (0x3c00, 0x3f80_0000), (0xc000, 0xc000_0000),
            (0x7bff, 0x477f_e000), (0x0400, 0x3880_0000),
            (0x0001, 0x3380_0000),
        ] {
            assert_eq!(half_to_f32(half), single);
            assert_eq!(f32_to_half(single, 0), half);
        }
    }

    #[test]
    fn half_rounding_and_special_values() {
        assert_eq!(f32_to_half(0x3f80_0000, 0), 0x3c00);
        assert_eq!(f32_to_half(0x7f80_0000, 0), 0x7c00);
        assert_eq!(f32_to_half(0xff80_0000, 0), 0xfc00);
        assert_eq!(f32_to_half(0x7fc0_0000, 0) & 0x7e00, 0x7e00);
        assert_eq!(half_to_f32(0x7c00), 0x7f80_0000);
        assert_eq!(half_to_f32(0xfc00), 0xff80_0000);
    }

    #[test]
    fn integer_lanes_wrap_and_compare_as_signed_values() {
        let mut a = [0u8; 32];
        let mut b = [0u8; 32];
        a[0] = 0xff;
        b[0] = 1;
        a[1] = 0x80;
        b[1] = 0x7f;
        let sum = do_binary(&a, &b, 16, BinaryOp::Add(1));
        assert_eq!(&sum[..2], &[0, 0xff]);
        let greater = do_binary(&a, &b, 16, BinaryOp::GreaterSigned(1));
        assert_eq!(&greater[..2], &[0, 0]);
        assert!(greater[16..].iter().all(|&x| x == 0));
    }

    #[test]
    fn byte_shuffle_is_confined_to_each_128_bit_lane() {
        let mut source = [0u8; 32];
        let mut control = [0u8; 32];
        for i in 0..32 {
            source[i] = i as u8;
            control[i] = 15 - (i as u8 & 15);
        }
        let shuffled = shuffle_bytes(&source, &control, 32);
        for i in 0..32 {
            let base = (i / 16) * 16;
            assert_eq!(shuffled[i], source[base + usize::from(control[i])]);
        }
    }

    #[test]
    fn permute_two_halves_obeys_zero_and_source_selectors() {
        let mut a = [0u8; 32];
        let mut b = [0u8; 32];
        for i in 0..32 {
            a[i] = i as u8;
            b[i] = (i + 32) as u8;
        }
        let out = permute2x128(&a, &b, 0x21);
        assert_eq!(&out[..16], &a[16..32]);
        assert_eq!(&out[16..], &b[..16]);
        let zeroed = permute2x128(&a, &b, 0x88);
        assert!(zeroed.iter().all(|&x| x == 0));
    }

    #[test]
    fn variable_shift_and_byte_shift_edge_cases() {
        let mut values = [0u8; 32];
        let mut counts = [0u8; 32];
        put_lane(&mut values, 0, 4, 0x8000_0000);
        put_lane(&mut values, 4, 4, 0x0000_0001);
        put_lane(&mut counts, 0, 4, 32);
        put_lane(&mut counts, 4, 4, 1);
        let shifted = shift_variable(&values, &counts, 16, 4, ShiftKind::RightArithmetic);
        assert_eq!(lane(&shifted, 0, 4), u64::from(u32::MAX));
        assert_eq!(lane(&shifted, 4, 4), 0);

        let bytes = [0u8; 32];
        assert!(shift_bytes(&bytes, 32, 16, true).iter().all(|&x| x == 0));
    }

    #[test]
    fn broadcast_and_blend_select_expected_lanes() {
        let mut source = [0u8; 32];
        let mut right = [0u8; 32];
        let mut mask = [0u8; 32];
        source[0] = 0x44;
        for i in 0..32 {
            right[i] = 0x99;
            mask[i] = if i % 2 == 0 { 0x80 } else { 0 };
        }
        let broad = broadcast_elements(&source, 32, 1);
        assert!(broad.iter().all(|&x| x == 0x44));
        let blended = blend_bytes(&source, &right, &mask, 32);
        for i in 0..32 {
            assert_eq!(blended[i], if i % 2 == 0 { 0x99 } else { 0 });
        }
    }

    #[test]
    fn avx2_lane_widening_and_even_dword_multiply() {
        let mut src = [0u8; 32];
        src[0] = 0xff;
        src[1] = 0x7f;
        let signed = extend_lanes(&src, 16, 1, 2, true);
        assert_eq!(lane(&signed, 0, 2), 0xffff);
        assert_eq!(lane(&signed, 2, 2), 0x007f);

        let mut a = [0u8; 32];
        let mut b = [0u8; 32];
        put_lane(&mut a, 0, 4, 3);
        put_lane(&mut b, 0, 4, 7);
        put_lane(&mut a, 8, 4, 5);
        put_lane(&mut b, 8, 4, 11);
        let result = multiply_even_dwords(&a, &b, 16, false);
        assert_eq!(lane(&result, 0, 8), 21);
        assert_eq!(lane(&result, 8, 8), 55);
    }
}
