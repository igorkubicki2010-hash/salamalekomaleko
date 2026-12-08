#![allow(unsafe_op_in_unsafe_fn)]
use std::io::{self, BufRead};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

// --- Constants & Types ---
const FILE_A: u64 = 0x0101010101010101;
const FILE_B: u64 = FILE_A << 1;
const FILE_G: u64 = FILE_A << 6;
const FILE_H: u64 = FILE_A << 7;
const NOT_FILE_A: u64 = !FILE_A;
const NOT_FILE_H: u64 = !FILE_H;
const NOT_FILE_AB: u64 = !(FILE_A | FILE_B);
const NOT_FILE_GH: u64 = !(FILE_G | FILE_H);

const RANK_1: u64 = 0x00000000000000FF;
const RANK_2: u64 = RANK_1 << 8;
const RANK_7: u64 = RANK_1 << 48;
const RANK_8: u64 = RANK_1 << 56;

const INF: i32 = 30000;
const MATE_VALUE: i32 = 29000;
const MATE_BOUND: i32 = 28000;

// Experimental LMR tuning: set to 0 for the original baseline, 1 for one-ply-less reduction.
const LMR_REDUCTION_OFFSET: i32 = 1;

// --- NNUE Bullet Constants & Structs ---
#[repr(C, align(64))]
#[derive(Copy, Clone)]
pub struct Accumulator {
    pub vals: [i16; 1024],
}

#[repr(C)]
pub struct Network {
    pub feature_weights: [Accumulator; 7680],
    pub feature_bias: Accumulator,
    pub output_weights: [[i16; 2048]; 8],
    pub output_bias: [i16; 8],
    pub _padding: [u8; 48],
}

static NETWORK: Network = unsafe {
    std::ptr::read_unaligned(include_bytes!("hornet_buckets_1024.bin").as_ptr() as *const Network)
};

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    #[inline]
    fn flip(self) -> Self {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Piece {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
    None = 6,
}

#[derive(Copy, Clone, PartialEq, Eq)]
struct Move(u32);

impl Move {
    const QUIET: u32 = 0;
    const DOUBLE_PUSH: u32 = 1;
    const KING_CASTLE: u32 = 2;
    const QUEEN_CASTLE: u32 = 3;
    const CAPTURE: u32 = 4;
    const EP_CAPTURE: u32 = 5;
    const PROMO_N: u32 = 8;
    const PROMO_B: u32 = 9;
    const PROMO_R: u32 = 10;
    const PROMO_Q: u32 = 11;

    #[inline]
    fn new(from: usize, to: usize, flags: u32) -> Self {
        Move((from as u32) | ((to as u32) << 6) | (flags << 12))
    }

    #[inline]
    fn from(self) -> usize {
        (self.0 & 0x3F) as usize
    }

    #[inline]
    fn to(self) -> usize {
        ((self.0 >> 6) & 0x3F) as usize
    }

    #[inline]
    fn flags(self) -> u32 {
        (self.0 >> 12) & 0xF
    }

    #[inline]
    fn is_capture(self) -> bool {
        (self.flags() & 4) != 0
    }

    #[inline]
    fn is_promotion(self) -> bool {
        (self.flags() & 8) != 0
    }

    #[inline]
    fn promo_piece(self) -> Piece {
        match self.flags() & 3 {
            0 => Piece::Knight,
            1 => Piece::Bishop,
            2 => Piece::Rook,
            _ => Piece::Queen,
        }
    }

    fn to_uci(self) -> String {
        let f_from = (self.from() % 8) as u8 + b'a';
        let r_from = (self.from() / 8) as u8 + b'1';
        let f_to = (self.to() % 8) as u8 + b'a';
        let r_to = (self.to() / 8) as u8 + b'1';
        let mut s = format!("{}{}{}{}", f_from as char, r_from as char, f_to as char, r_to as char);
        if self.is_promotion() {
            let p_char = match self.promo_piece() {
                Piece::Knight => 'n',
                Piece::Bishop => 'b',
                Piece::Rook => 'r',
                _ => 'q',
            };
            s.push(p_char);
        }
        s
    }
}

// --- Stack-Allocated MoveList with Pick-Best Ordering ---
struct ScoredMoveList {
    moves: [Move; 256],
    scores: [i32; 256],
    count: usize,
}

impl ScoredMoveList {
    #[inline]
    fn new() -> Self {
        ScoredMoveList {
            moves: [Move(0); 256],
            scores: [0; 256],
            count: 0,
        }
    }

    #[inline]
    fn push(&mut self, m: Move, score: i32) {
        self.moves[self.count] = m;
        self.scores[self.count] = score;
        self.count += 1;
    }

    #[inline]
    fn pick_best(&mut self, start: usize) -> Option<(Move, i32)> {
        if start >= self.count {
            return None;
        }
        let mut best_idx = start;
        let mut best_score = self.scores[start];
        for i in (start + 1)..self.count {
            if self.scores[i] > best_score {
                best_score = self.scores[i];
                best_idx = i;
            }
        }
        self.moves.swap(start, best_idx);
        self.scores.swap(start, best_idx);
        Some((self.moves[start], self.scores[start]))
    }
}

// --- Zobrist Hashing ---
struct Zobrist {
    piece_keys: [[[u64; 64]; 6]; 2],
    side_key: u64,
    castling_keys: [u64; 16],
    ep_keys: [u64; 64],
}

impl Zobrist {
    fn new() -> Self {
        let mut seed: u64 = 1070372;
        let mut next_rand = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let mut piece_keys = [[[0; 64]; 6]; 2];
        for c in 0..2 {
            for p in 0..6 {
                for sq in 0..64 {
                    piece_keys[c][p][sq] = next_rand();
                }
            }
        }
        let side_key = next_rand();
        let mut castling_keys = [0; 16];
        for i in 0..16 {
            castling_keys[i] = next_rand();
        }
        let mut ep_keys = [0; 64];
        for i in 0..64 {
            ep_keys[i] = next_rand();
        }

        Zobrist {
            piece_keys,
            side_key,
            castling_keys,
            ep_keys,
        }
    }
}

// --- Transposition Table ---
const TT_SIZE: usize = 0x2000000;

struct TranspositionTable {
    table: Vec<AtomicU64>,
}

impl TranspositionTable {
    fn new() -> Self {
        let mut table = Vec::with_capacity(TT_SIZE);
        for _ in 0..TT_SIZE {
            table.push(AtomicU64::new(0));
        }
        TranspositionTable { table }
    }

    fn clear(&self) {
        for entry in &self.table {
            entry.store(0, Ordering::Relaxed);
        }
    }

    #[inline]
    fn store(&self, zobrist_key: u64, depth: i32, score: i32, flag: u8, best_move: Move, ply: i32) {
        let index = (zobrist_key as usize) % TT_SIZE;
        let key_sig = (zobrist_key >> 48) & 0xFFFF;
        let bm = best_move.0 & 0x3FFFFF;
        let score_to_store = if score > MATE_BOUND {
            score + ply
        } else if score < -MATE_BOUND {
            score - ply
        } else {
            score
        };
        let s = (score_to_store + MATE_VALUE) as u64 & 0xFFFF;
        let val = (key_sig << 48) | ((depth as u64 & 0xFF) << 40) | ((flag as u64 & 3) << 38) | (s << 22) | (bm as u64);
        self.table[index].store(val, Ordering::Relaxed);
    }

    #[inline]
    fn probe(&self, zobrist_key: u64, depth: i32, alpha: &mut i32, beta: &mut i32, ply: i32) -> (Option<Move>, Option<i32>, i32, u8) {
        let index = (zobrist_key as usize) % TT_SIZE;
        let val = self.table[index].load(Ordering::Relaxed);
        if val == 0 {
            return (None, None, 0, 3);
        }
        let key_sig = (val >> 48) & 0xFFFF;
        if key_sig != ((zobrist_key >> 48) & 0xFFFF) {
            return (None, None, 0, 3);
        }

        let stored_depth = ((val >> 40) & 0xFF) as i32;
        let flag = ((val >> 38) & 3) as u8;
        let score = (((val >> 22) & 0xFFFF) as i32) - MATE_VALUE;
        let bm_u32 = (val & 0x3FFFFF) as u32;
        let best_move = if bm_u32 != 0 { Some(Move(bm_u32)) } else { None };

        if stored_depth >= depth {
            let mut adj_score = score;
            if adj_score > MATE_BOUND { adj_score -= ply; }
            else if adj_score < -MATE_BOUND { adj_score += ply; }

            if flag == 0 {
                return (best_move, Some(adj_score), stored_depth, flag);
            } else if flag == 1 && adj_score <= *alpha {
                return (best_move, Some(adj_score), stored_depth, flag);
            } else if flag == 2 && adj_score >= *beta {
                return (best_move, Some(adj_score), stored_depth, flag);
            }
        }

        (best_move, None, stored_depth, flag)
    }

    #[inline]
    fn probe_move(&self, zobrist_key: u64) -> Option<Move> {
        let index = (zobrist_key as usize) % TT_SIZE;
        let val = self.table[index].load(Ordering::Relaxed);
        if val == 0 { return None; }
        if (val >> 48) & 0xFFFF != ((zobrist_key >> 48) & 0xFFFF) { return None; }
        let bm_u32 = (val & 0x3FFFFF) as u32;
        if bm_u32 != 0 { Some(Move(bm_u32)) } else { None }
    }
}

// --- Attack Tables ---
struct AttackTables {
    knight: [u64; 64],
    king: [u64; 64],
    pawn: [[u64; 64]; 2],
}

impl AttackTables {
    fn new() -> Self {
        let mut tables = AttackTables {
            knight: [0; 64],
            king: [0; 64],
            pawn: [[0; 64]; 2],
        };

        for sq in 0..64 {
            let b = 1u64 << sq;
            let n1 = (b & NOT_FILE_H) << 17;
            let n2 = (b & NOT_FILE_A) << 15;
            let n3 = (b & NOT_FILE_GH) << 10;
            let n4 = (b & NOT_FILE_AB) << 6;
            let n5 = (b & NOT_FILE_A) >> 17;
            let n6 = (b & NOT_FILE_H) >> 15;
            let n7 = (b & NOT_FILE_AB) >> 10;
            let n8 = (b & NOT_FILE_GH) >> 6;
            tables.knight[sq] = n1 | n2 | n3 | n4 | n5 | n6 | n7 | n8;

            let k1 = (b & NOT_FILE_H) << 1;
            let k2 = (b & NOT_FILE_A) >> 1;
            let k3 = b << 8;
            let k4 = b >> 8;
            let k5 = (b & NOT_FILE_H) << 9;
            let k6 = (b & NOT_FILE_A) << 7;
            let k7 = (b & NOT_FILE_H) >> 7;
            let k8 = (b & NOT_FILE_A) >> 9;
            tables.king[sq] = k1 | k2 | k3 | k4 | k5 | k6 | k7 | k8;

            tables.pawn[Color::White as usize][sq] = ((b & NOT_FILE_A) << 7) | ((b & NOT_FILE_H) << 9);
            tables.pawn[Color::Black as usize][sq] = ((b & NOT_FILE_H) >> 7) | ((b & NOT_FILE_A) >> 9);
        }
        tables
    }
}

#[inline]
fn bishop_attacks(sq: usize, occ: u64) -> u64 {
    let mut attacks = 0u64;
    let r = (sq / 8) as isize;
    let f = (sq % 8) as isize;

    let mut tr = r + 1;
    let mut tf = f + 1;
    while tr <= 7 && tf <= 7 {
        let bit = 1u64 << (tr * 8 + tf);
        attacks |= bit;
        if (occ & bit) != 0 { break; }
        tr += 1; tf += 1;
    }
    tr = r + 1;
    tf = f - 1;
    while tr <= 7 && tf >= 0 {
        let bit = 1u64 << (tr * 8 + tf);
        attacks |= bit;
        if (occ & bit) != 0 { break; }
        tr += 1; tf -= 1;
    }
    tr = r - 1;
    tf = f + 1;
    while tr >= 0 && tf <= 7 {
        let bit = 1u64 << (tr * 8 + tf);
        attacks |= bit;
        if (occ & bit) != 0 { break; }
        tr -= 1; tf += 1;
    }
    tr = r - 1;
    tf = f - 1;
    while tr >= 0 && tf >= 0 {
        let bit = 1u64 << (tr * 8 + tf);
        attacks |= bit;
        if (occ & bit) != 0 { break; }
        tr -= 1; tf -= 1;
    }
    attacks
}

#[inline]
fn rook_attacks(sq: usize, occ: u64) -> u64 {
    let mut attacks = 0u64;
    let r = (sq / 8) as isize;
    let f = (sq % 8) as isize;

    for tr in (r + 1)..=7 {
        let bit = 1u64 << (tr * 8 + f);
        attacks |= bit;
        if (occ & bit) != 0 { break; }
    }
    for tr in (0..r).rev() {
        let bit = 1u64 << (tr * 8 + f);
        attacks |= bit;
        if (occ & bit) != 0 { break; }
    }
    for tf in (f + 1)..=7 {
        let bit = 1u64 << (r * 8 + tf);
        attacks |= bit;
        if (occ & bit) != 0 { break; }
    }
    for tf in (0..f).rev() {
        let bit = 1u64 << (r * 8 + tf);
        attacks |= bit;
        if (occ & bit) != 0 { break; }
    }
    attacks
}

#[inline]
fn queen_attacks(sq: usize, occ: u64) -> u64 {
    bishop_attacks(sq, occ) | rook_attacks(sq, occ)
}

const PIECE_VALUES: [i32; 6] = [100, 320, 330, 500, 900, 20000];

// --- NNUE Feature Indexing & Mirrored Buckets ---
#[rustfmt::skip]
const BUCKET_LAYOUT: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    8, 8, 8, 8,
    8, 8, 8, 8,
    9, 9, 9, 9,
    9, 9, 9, 9,
];

#[inline]
fn get_feature_index(perspective: Color, piece_color: Color, piece_type: Piece, sq: usize, king_sq: usize) -> usize {
    let rel_king = if perspective == Color::White { king_sq } else { king_sq ^ 56 };
    let king_file = rel_king % 8;
    let king_rank = rel_king / 8;
    let mirror = if king_file >= 4 { 7 } else { 0 };
    let bucket = BUCKET_LAYOUT[king_rank * 4 + (king_file ^ mirror)];

    let rel_sq = (if perspective == Color::White { sq } else { sq ^ 56 }) ^ mirror;
    let rel_color = if perspective == piece_color { 0 } else { 1 };

    bucket * 768 + rel_color * 384 + (piece_type as usize) * 64 + rel_sq
}

#[inline]
fn compute_king_bucket_and_mirror(king_sq: usize, perspective: Color) -> (usize, usize) {
    let rel_king = if perspective == Color::White { king_sq } else { king_sq ^ 56 };
    let king_file = rel_king % 8;
    let king_rank = rel_king / 8;
    let mirror = if king_file >= 4 { 7 } else { 0 };
    let bucket = BUCKET_LAYOUT[king_rank * 4 + (king_file ^ mirror)];
    (bucket, mirror)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accumulator_add_avx2(acc: &mut Accumulator, weights: &[i16; 1024]) {
    for i in (0..1024).step_by(16) {
        let a = _mm256_loadu_si256(acc.vals.as_ptr().add(i) as *const __m256i);
        let w = _mm256_loadu_si256(weights.as_ptr().add(i) as *const __m256i);
        let res = _mm256_add_epi16(a, w);
        _mm256_storeu_si256(acc.vals.as_mut_ptr().add(i) as *mut __m256i, res);
    }
}

#[inline]
unsafe fn accumulator_add(acc: &mut Accumulator, feat_idx: usize) {
    let weights = &NETWORK.feature_weights[feat_idx].vals;
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            accumulator_add_avx2(acc, weights);
            return;
        }
    }
    for i in 0..1024 {
        acc.vals[i] += weights[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accumulator_sub_avx2(acc: &mut Accumulator, weights: &[i16; 1024]) {
    for i in (0..1024).step_by(16) {
        let a = _mm256_loadu_si256(acc.vals.as_ptr().add(i) as *const __m256i);
        let w = _mm256_loadu_si256(weights.as_ptr().add(i) as *const __m256i);
        let res = _mm256_sub_epi16(a, w);
        _mm256_storeu_si256(acc.vals.as_mut_ptr().add(i) as *mut __m256i, res);
    }
}

#[inline]
unsafe fn accumulator_sub(acc: &mut Accumulator, feat_idx: usize) {
    let weights = &NETWORK.feature_weights[feat_idx].vals;
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            accumulator_sub_avx2(acc, weights);
            return;
        }
    }
    for i in 0..1024 {
        acc.vals[i] -= weights[i];
    }
}

// --- Board State ---
#[derive(Clone)]
struct Board {
    pieces: [[u64; 6]; 2],
    occ: [u64; 2],
    all_occ: u64,
    mailbox: [Piece; 64],
    side: Color,
    castling: u8,
    ep_sq: Option<usize>,
    zobrist_key: u64,
    white_accumulator: Accumulator,
    black_accumulator: Accumulator,
    white_king_sq: usize,
    black_king_sq: usize,
}

const CASTLING_MASK: [u8; 64] = {
    let mut mask = [15u8; 64];
    mask[0] = 13;
    mask[4] = 12;
    mask[7] = 14;
    mask[56] = 7;
    mask[60] = 3;
    mask[63] = 11;
    mask
};

impl Board {
    fn from_fen(fen: &str, zobrist: &Zobrist) -> Result<Self, &'static str> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err("Invalid FEN: insufficient fields");
        }

        let mut board = Board {
            pieces: [[0; 6]; 2],
            occ: [0; 2],
            all_occ: 0,
            mailbox: [Piece::None; 64],
            side: Color::White,
            castling: 0,
            ep_sq: None,
            zobrist_key: 0,
            white_accumulator: NETWORK.feature_bias,
            black_accumulator: NETWORK.feature_bias,
            white_king_sq: 4,
            black_king_sq: 60,
        };

        let mut rank = 7isize;
        let mut file = 0isize;
        for ch in parts[0].chars() {
            if ch == '/' {
                rank -= 1;
                file = 0;
            } else if let Some(digit) = ch.to_digit(10) {
                file += digit as isize;
            } else {
                if rank < 0 || file > 7 {
                    return Err("Invalid FEN: bounds exceeded");
                }
                let sq = (rank * 8 + file) as usize;
                let (color, piece) = match ch {
                    'P' => (Color::White, Piece::Pawn),
                    'N' => (Color::White, Piece::Knight),
                    'B' => (Color::White, Piece::Bishop),
                    'R' => (Color::White, Piece::Rook),
                    'Q' => (Color::White, Piece::Queen),
                    'K' => (Color::White, Piece::King),
                    'p' => (Color::Black, Piece::Pawn),
                    'n' => (Color::Black, Piece::Knight),
                    'b' => (Color::Black, Piece::Bishop),
                    'r' => (Color::Black, Piece::Rook),
                    'q' => (Color::Black, Piece::Queen),
                    'k' => (Color::Black, Piece::King),
                    _ => return Err("Invalid FEN: unknown piece"),
                };
                board.put_piece_init(color, piece, sq, zobrist);
                file += 1;
            }
        }

        board.white_king_sq = board.pieces[Color::White as usize][Piece::King as usize].trailing_zeros() as usize;
        board.black_king_sq = board.pieces[Color::Black as usize][Piece::King as usize].trailing_zeros() as usize;
        board.refresh_accumulator(Color::White);
        board.refresh_accumulator(Color::Black);

        board.side = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            _ => return Err("Invalid FEN: active color"),
        };
        if board.side == Color::Black {
            board.zobrist_key ^= zobrist.side_key;
        }

        if parts[2] != "-" {
            for ch in parts[2].chars() {
                match ch {
                    'K' => board.castling |= 1,
                    'Q' => board.castling |= 2,
                    'k' => board.castling |= 4,
                    'q' => board.castling |= 8,
                    _ => {}
                }
            }
        }
        board.zobrist_key ^= zobrist.castling_keys[board.castling as usize];

        if parts[3] != "-" {
            let bytes = parts[3].as_bytes();
            if bytes.len() == 2 {
                let f = (bytes[0] as isize) - ('a' as isize);
                let r = (bytes[1] as isize) - ('1' as isize);
                if (0..=7).contains(&f) && (0..=7).contains(&r) {
                    let sq = (r * 8 + f) as usize;
                    board.ep_sq = Some(sq);
                    board.zobrist_key ^= zobrist.ep_keys[sq];
                }
            }
        }

        Ok(board)
    }

    fn refresh_accumulator(&mut self, perspective: Color) {
        let acc = if perspective == Color::White {
            &mut self.white_accumulator
        } else {
            &mut self.black_accumulator
        };
        *acc = NETWORK.feature_bias;

        let king_sq = if perspective == Color::White {
            self.white_king_sq
        } else {
            self.black_king_sq
        };

        for color_idx in 0..2 {
            let color = if color_idx == 0 { Color::White } else { Color::Black };
            for p_idx in 0..6 {
                let piece = match p_idx {
                    0 => Piece::Pawn,
                    1 => Piece::Knight,
                    2 => Piece::Bishop,
                    3 => Piece::Rook,
                    4 => Piece::Queen,
                    _ => Piece::King,
                };
                let mut bb = self.pieces[color_idx][p_idx];
                while bb != 0 {
                    let sq = bb.trailing_zeros() as usize;
                    let feat_idx = get_feature_index(perspective, color, piece, sq, king_sq);
                    unsafe {
                        accumulator_add(acc, feat_idx);
                    }
                    bb &= bb - 1;
                }
            }
        }
    }

    #[inline]
    fn put_piece_init(&mut self, color: Color, piece: Piece, sq: usize, zobrist: &Zobrist) {
        let bit = 1u64 << sq;
        let p_idx = piece as usize;
        if p_idx < 6 {
            self.pieces[color as usize][p_idx] |= bit;
            self.zobrist_key ^= zobrist.piece_keys[color as usize][p_idx][sq];
        }
        self.occ[color as usize] |= bit;
        self.all_occ |= bit;
        self.mailbox[sq] = piece;
    }

    #[inline]
    fn put_piece(&mut self, color: Color, piece: Piece, sq: usize, zobrist: &Zobrist) {
        let bit = 1u64 << sq;
        let p_idx = piece as usize;
        if p_idx < 6 {
            self.pieces[color as usize][p_idx] |= bit;
            self.zobrist_key ^= zobrist.piece_keys[color as usize][p_idx][sq];
            unsafe {
                let w_ksq = self.white_king_sq;
                let b_ksq = self.black_king_sq;
                accumulator_add(&mut self.white_accumulator, get_feature_index(Color::White, color, piece, sq, w_ksq));
                accumulator_add(&mut self.black_accumulator, get_feature_index(Color::Black, color, piece, sq, b_ksq));
            }
        }
        self.occ[color as usize] |= bit;
        self.all_occ |= bit;
        self.mailbox[sq] = piece;
    }

    #[inline]
    fn remove_piece(&mut self, color: Color, piece: Piece, sq: usize, zobrist: &Zobrist) {
        let bit = 1u64 << sq;
        let p_idx = piece as usize;
        if p_idx < 6 {
            self.pieces[color as usize][p_idx] &= !bit;
            self.zobrist_key ^= zobrist.piece_keys[color as usize][p_idx][sq];
            unsafe {
                let w_ksq = self.white_king_sq;
                let b_ksq = self.black_king_sq;
                accumulator_sub(&mut self.white_accumulator, get_feature_index(Color::White, color, piece, sq, w_ksq));
                accumulator_sub(&mut self.black_accumulator, get_feature_index(Color::Black, color, piece, sq, b_ksq));
            }
        }
        self.occ[color as usize] &= !bit;
        self.all_occ &= !bit;
        self.mailbox[sq] = Piece::None;
    }

    #[inline]
    fn move_piece(&mut self, color: Color, piece: Piece, from: usize, to: usize, zobrist: &Zobrist) {
        let from_to = (1u64 << from) | (1u64 << to);
        let p_idx = piece as usize;
        if p_idx < 6 {
            self.pieces[color as usize][p_idx] ^= from_to;
            let k = zobrist.piece_keys[color as usize][p_idx];
            self.zobrist_key ^= k[from] ^ k[to];
            unsafe {
                let w_ksq = self.white_king_sq;
                let b_ksq = self.black_king_sq;
                accumulator_sub(&mut self.white_accumulator, get_feature_index(Color::White, color, piece, from, w_ksq));
                accumulator_sub(&mut self.black_accumulator, get_feature_index(Color::Black, color, piece, from, b_ksq));
                accumulator_add(&mut self.white_accumulator, get_feature_index(Color::White, color, piece, to, w_ksq));
                accumulator_add(&mut self.black_accumulator, get_feature_index(Color::Black, color, piece, to, b_ksq));
            }
        }
        self.occ[color as usize] ^= from_to;
        self.all_occ ^= from_to;
        self.mailbox[from] = Piece::None;
        self.mailbox[to] = piece;

        if piece == Piece::King {
            if color == Color::White {
                self.white_king_sq = to;
            } else {
                self.black_king_sq = to;
            }
        }
    }

    #[inline]
    fn is_square_attacked(&self, sq: usize, by_side: Color, tables: &AttackTables) -> bool {
        let us = by_side as usize;
        if (tables.pawn[by_side.flip() as usize][sq] & self.pieces[us][Piece::Pawn as usize]) != 0 {
            return true;
        }
        if (tables.knight[sq] & self.pieces[us][Piece::Knight as usize]) != 0 {
            return true;
        }
        if (tables.king[sq] & self.pieces[us][Piece::King as usize]) != 0 {
            return true;
        }
        let bishops_queens = self.pieces[us][Piece::Bishop as usize] | self.pieces[us][Piece::Queen as usize];
        if (bishop_attacks(sq, self.all_occ) & bishops_queens) != 0 {
            return true;
        }
        let rooks_queens = self.pieces[us][Piece::Rook as usize] | self.pieces[us][Piece::Queen as usize];
        if (rook_attacks(sq, self.all_occ) & rooks_queens) != 0 {
            return true;
        }
        false
    }

    fn make_move(&self, m: Move, tables: &AttackTables, zobrist: &Zobrist) -> Option<Board> {
        let mut next = self.clone();
        let us = self.side;
        let them = us.flip();
        let from = m.from();
        let to = m.to();
        let flags = m.flags();
        let piece = self.mailbox[from];

        let old_w_ksq = self.white_king_sq;
        let old_b_ksq = self.black_king_sq;

        if let Some(ep) = next.ep_sq {
            next.zobrist_key ^= zobrist.ep_keys[ep];
        }
        next.ep_sq = None;
        next.zobrist_key ^= zobrist.castling_keys[next.castling as usize];

        if m.is_capture() {
            if flags == Move::EP_CAPTURE {
                let cap_sq = match us {
                    Color::White => to - 8,
                    Color::Black => to + 8,
                };
                next.remove_piece(them, Piece::Pawn, cap_sq, zobrist);
            } else {
                let captured = self.mailbox[to];
                next.remove_piece(them, captured, to, zobrist);
            }
        }

        if m.is_promotion() {
            next.remove_piece(us, Piece::Pawn, from, zobrist);
            next.put_piece(us, m.promo_piece(), to, zobrist);
        } else {
            next.move_piece(us, piece, from, to, zobrist);
        }

        match flags {
            Move::DOUBLE_PUSH => {
                let ep = match us {
                    Color::White => from + 8,
                    Color::Black => from - 8,
                };
                next.ep_sq = Some(ep);
                next.zobrist_key ^= zobrist.ep_keys[ep];
            }
            Move::KING_CASTLE => match us {
                Color::White => next.move_piece(Color::White, Piece::Rook, 7, 5, zobrist),
                Color::Black => next.move_piece(Color::Black, Piece::Rook, 63, 61, zobrist),
            },
            Move::QUEEN_CASTLE => match us {
                Color::White => next.move_piece(Color::White, Piece::Rook, 0, 3, zobrist),
                Color::Black => next.move_piece(Color::Black, Piece::Rook, 56, 59, zobrist),
            },
            _ => {}
        }

        next.castling &= CASTLING_MASK[from] & CASTLING_MASK[to];
        next.zobrist_key ^= zobrist.castling_keys[next.castling as usize];

        next.side = them;
        next.zobrist_key ^= zobrist.side_key;

        next.white_king_sq = next.pieces[Color::White as usize][Piece::King as usize].trailing_zeros() as usize;
        next.black_king_sq = next.pieces[Color::Black as usize][Piece::King as usize].trailing_zeros() as usize;

        let new_w_ksq = next.white_king_sq;
        let new_b_ksq = next.black_king_sq;

        let (old_wb, old_wm) = compute_king_bucket_and_mirror(old_w_ksq, Color::White);
        let (new_wb, new_wm) = compute_king_bucket_and_mirror(new_w_ksq, Color::White);
        if old_wb != new_wb || old_wm != new_wm || (piece == Piece::King && us == Color::White) {
            next.refresh_accumulator(Color::White);
        }

        let (old_bb, old_bm) = compute_king_bucket_and_mirror(old_b_ksq, Color::Black);
        let (new_bb, new_bm) = compute_king_bucket_and_mirror(new_b_ksq, Color::Black);
        if old_bb != new_bb || old_bm != new_bm || (piece == Piece::King && us == Color::Black) {
            next.refresh_accumulator(Color::Black);
        }

        let king_sq = next.pieces[us as usize][Piece::King as usize].trailing_zeros() as usize;
        if next.is_square_attacked(king_sq, them, tables) {
            None
        } else {
            Some(next)
        }
    }

    fn generate_pseudo_legal(&self, tables: &AttackTables, moves: &mut ScoredMoveList) {
        let us = self.side;
        let them = us.flip();
        let us_idx = us as usize;
        let them_idx = them as usize;
        let our_occ = self.occ[us_idx];
        let their_occ = self.occ[them_idx];
        let empty = !self.all_occ;

        // Pawns
        let pawns = self.pieces[us_idx][Piece::Pawn as usize];
        if us == Color::White {
            let single = (pawns << 8) & empty;
            let mut quiet_push = single & !RANK_8;
            while quiet_push != 0 {
                let to = quiet_push.trailing_zeros() as usize;
                moves.push(Move::new(to - 8, to, Move::QUIET), 0);
                quiet_push &= quiet_push - 1;
            }
            let mut promo_push = single & RANK_8;
            while promo_push != 0 {
                let to = promo_push.trailing_zeros() as usize;
                let from = to - 8;
                moves.push(Move::new(from, to, Move::PROMO_Q), 900);
                moves.push(Move::new(from, to, Move::PROMO_R), 500);
                moves.push(Move::new(from, to, Move::PROMO_B), 330);
                moves.push(Move::new(from, to, Move::PROMO_N), 320);
                promo_push &= promo_push - 1;
            }
            let mut double = ((single & (RANK_2 << 8)) << 8) & empty;
            while double != 0 {
                let to = double.trailing_zeros() as usize;
                moves.push(Move::new(to - 16, to, Move::DOUBLE_PUSH), 0);
                double &= double - 1;
            }
            let mut p_copy = pawns;
            while p_copy != 0 {
                let from = p_copy.trailing_zeros() as usize;
                let mut attacks = tables.pawn[us_idx][from] & their_occ;
                while attacks != 0 {
                    let to = attacks.trailing_zeros() as usize;
                    let victim = self.mailbox[to];
                    let v_val = if (victim as usize) < 6 { PIECE_VALUES[victim as usize] } else { 0 };
                    let cap_score = 10000 + v_val * 6 - 100;
                    if (1u64 << to) & RANK_8 != 0 {
                        moves.push(Move::new(from, to, Move::PROMO_Q | Move::CAPTURE), cap_score + 900);
                        moves.push(Move::new(from, to, Move::PROMO_R | Move::CAPTURE), cap_score + 500);
                        moves.push(Move::new(from, to, Move::PROMO_B | Move::CAPTURE), cap_score + 330);
                        moves.push(Move::new(from, to, Move::PROMO_N | Move::CAPTURE), cap_score + 320);
                    } else {
                        moves.push(Move::new(from, to, Move::CAPTURE), cap_score);
                    }
                    attacks &= attacks - 1;
                }
                if let Some(ep) = self.ep_sq {
                    if ep >= 8 && self.mailbox[ep - 8] == Piece::Pawn
                        && (tables.pawn[us_idx][from] & (1u64 << ep)) != 0 {
                        moves.push(Move::new(from, ep, Move::EP_CAPTURE), 10500);
                    }
                }
                p_copy &= p_copy - 1;
            }
        } else {
            let single = (pawns >> 8) & empty;
            let mut quiet_push = single & !RANK_1;
            while quiet_push != 0 {
                let to = quiet_push.trailing_zeros() as usize;
                moves.push(Move::new(to + 8, to, Move::QUIET), 0);
                quiet_push &= quiet_push - 1;
            }
            let mut promo_push = single & RANK_1;
            while promo_push != 0 {
                let to = promo_push.trailing_zeros() as usize;
                let from = to + 8;
                moves.push(Move::new(from, to, Move::PROMO_Q), 900);
                moves.push(Move::new(from, to, Move::PROMO_R), 500);
                moves.push(Move::new(from, to, Move::PROMO_B), 330);
                moves.push(Move::new(from, to, Move::PROMO_N), 320);
                promo_push &= promo_push - 1;
            }
            let mut double = ((single & (RANK_7 >> 8)) >> 8) & empty;
            while double != 0 {
                let to = double.trailing_zeros() as usize;
                moves.push(Move::new(to + 16, to, Move::DOUBLE_PUSH), 0);
                double &= double - 1;
            }
            let mut p_copy = pawns;
            while p_copy != 0 {
                let from = p_copy.trailing_zeros() as usize;
                let mut attacks = tables.pawn[us_idx][from] & their_occ;
                while attacks != 0 {
                    let to = attacks.trailing_zeros() as usize;
                    let victim = self.mailbox[to];
                    let v_val = if (victim as usize) < 6 { PIECE_VALUES[victim as usize] } else { 0 };
                    let cap_score = 10000 + v_val * 6 - 100;
                    if (1u64 << to) & RANK_1 != 0 {
                        moves.push(Move::new(from, to, Move::PROMO_Q | Move::CAPTURE), cap_score + 900);
                        moves.push(Move::new(from, to, Move::PROMO_R | Move::CAPTURE), cap_score + 500);
                        moves.push(Move::new(from, to, Move::PROMO_B | Move::CAPTURE), cap_score + 330);
                        moves.push(Move::new(from, to, Move::PROMO_N | Move::CAPTURE), cap_score + 320);
                    } else {
                        moves.push(Move::new(from, to, Move::CAPTURE), cap_score);
                    }
                    attacks &= attacks - 1;
                }
                if let Some(ep) = self.ep_sq {
                    if ep + 8 < 64 && self.mailbox[ep + 8] == Piece::Pawn
                        && (tables.pawn[us_idx][from] & (1u64 << ep)) != 0 {
                        moves.push(Move::new(from, ep, Move::EP_CAPTURE), 10500);
                    }
                }
                p_copy &= p_copy - 1;
            }
        }

        // Knights
        let mut knights = self.pieces[us_idx][Piece::Knight as usize];
        while knights != 0 {
            let from = knights.trailing_zeros() as usize;
            let mut targets = tables.knight[from] & !our_occ;
            while targets != 0 {
                let to = targets.trailing_zeros() as usize;
                let is_cap = (their_occ & (1u64 << to)) != 0;
                let flag = if is_cap { Move::CAPTURE } else { Move::QUIET };
                let score = if is_cap {
                    let victim = self.mailbox[to];
                    let v_val = if (victim as usize) < 6 { PIECE_VALUES[victim as usize] } else { 0 };
                    10000 + v_val * 6 - 320
                } else { 0 };
                moves.push(Move::new(from, to, flag), score);
                targets &= targets - 1;
            }
            knights &= knights - 1;
        }

        // Bishops
        let mut bishops = self.pieces[us_idx][Piece::Bishop as usize];
        while bishops != 0 {
            let from = bishops.trailing_zeros() as usize;
            let mut targets = bishop_attacks(from, self.all_occ) & !our_occ;
            while targets != 0 {
                let to = targets.trailing_zeros() as usize;
                let is_cap = (their_occ & (1u64 << to)) != 0;
                let flag = if is_cap { Move::CAPTURE } else { Move::QUIET };
                let score = if is_cap {
                    let victim = self.mailbox[to];
                    let v_val = if (victim as usize) < 6 { PIECE_VALUES[victim as usize] } else { 0 };
                    10000 + v_val * 6 - 330
                } else { 0 };
                moves.push(Move::new(from, to, flag), score);
                targets &= targets - 1;
            }
            bishops &= bishops - 1;
        }

        // Rooks
        let mut rooks = self.pieces[us_idx][Piece::Rook as usize];
        while rooks != 0 {
            let from = rooks.trailing_zeros() as usize;
            let mut targets = rook_attacks(from, self.all_occ) & !our_occ;
            while targets != 0 {
                let to = targets.trailing_zeros() as usize;
                let is_cap = (their_occ & (1u64 << to)) != 0;
                let flag = if is_cap { Move::CAPTURE } else { Move::QUIET };
                let score = if is_cap {
                    let victim = self.mailbox[to];
                    let v_val = if (victim as usize) < 6 { PIECE_VALUES[victim as usize] } else { 0 };
                    10000 + v_val * 6 - 500
                } else { 0 };
                moves.push(Move::new(from, to, flag), score);
                targets &= targets - 1;
            }
            rooks &= rooks - 1;
        }

        // Queens
        let mut queens = self.pieces[us_idx][Piece::Queen as usize];
        while queens != 0 {
            let from = queens.trailing_zeros() as usize;
            let mut targets = queen_attacks(from, self.all_occ) & !our_occ;
            while targets != 0 {
                let to = targets.trailing_zeros() as usize;
                let is_cap = (their_occ & (1u64 << to)) != 0;
                let flag = if is_cap { Move::CAPTURE } else { Move::QUIET };
                let score = if is_cap {
                    let victim = self.mailbox[to];
                    let v_val = if (victim as usize) < 6 { PIECE_VALUES[victim as usize] } else { 0 };
                    10000 + v_val * 6 - 900
                } else { 0 };
                moves.push(Move::new(from, to, flag), score);
                targets &= targets - 1;
            }
            queens &= queens - 1;
        }

        // King & Castling
        let king_sq = self.pieces[us_idx][Piece::King as usize].trailing_zeros() as usize;
        let mut targets = tables.king[king_sq] & !our_occ;
        while targets != 0 {
            let to = targets.trailing_zeros() as usize;
            let is_cap = (their_occ & (1u64 << to)) != 0;
            let flag = if is_cap { Move::CAPTURE } else { Move::QUIET };
            let score = if is_cap {
                let victim = self.mailbox[to];
                let v_val = if (victim as usize) < 6 { PIECE_VALUES[victim as usize] } else { 0 };
                10000 + v_val * 6 - 20000
            } else { 0 };
            moves.push(Move::new(king_sq, to, flag), score);
            targets &= targets - 1;
        }

        if us == Color::White {
            if (self.castling & 1) != 0 && self.mailbox[4] == Piece::King && self.mailbox[7] == Piece::Rook && (self.all_occ & 0x60) == 0 {
                if !self.is_square_attacked(4, them, tables) && !self.is_square_attacked(5, them, tables) {
                    moves.push(Move::new(4, 6, Move::KING_CASTLE), 8000);
                }
            }
            if (self.castling & 2) != 0 && self.mailbox[4] == Piece::King && self.mailbox[0] == Piece::Rook && (self.all_occ & 0x0E) == 0 {
                if !self.is_square_attacked(4, them, tables) && !self.is_square_attacked(3, them, tables) {
                    moves.push(Move::new(4, 2, Move::QUEEN_CASTLE), 8000);
                }
            }
        } else {
            if (self.castling & 4) != 0 && self.mailbox[60] == Piece::King && self.mailbox[63] == Piece::Rook && (self.all_occ & (0x60u64 << 56)) == 0 {
                if !self.is_square_attacked(60, them, tables) && !self.is_square_attacked(61, them, tables) {
                    moves.push(Move::new(60, 62, Move::KING_CASTLE), 8000);
                }
            }
            if (self.castling & 8) != 0 && self.mailbox[60] == Piece::King && self.mailbox[56] == Piece::Rook && (self.all_occ & (0x0Eu64 << 56)) == 0 {
                if !self.is_square_attacked(60, them, tables) && !self.is_square_attacked(59, them, tables) {
                    moves.push(Move::new(60, 58, Move::QUEEN_CASTLE), 8000);
                }
            }
        }
    }
}

// AVX2 SCReLU dot product. Runtime-dispatched so the binary remains portable
// to x86_64 CPUs without AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn evaluate_nnue_avx2(us: &Accumulator, them: &Accumulator, bucket: usize) -> i32 {
    let zero = _mm256_setzero_si256();
    let maxv = _mm256_set1_epi16(255);
    let mask127 = _mm256_set1_epi16(127);
    let highbit = _mm256_set1_epi16(128);
    let mut total = _mm256_setzero_si256();
    for i in (0..1024).step_by(16) {
        let u = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(us.vals.as_ptr().add(i) as *const __m256i), zero), maxv);
        let t = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(them.vals.as_ptr().add(i) as *const __m256i), zero), maxv);
        let wu = _mm256_loadu_si256(NETWORK.output_weights[bucket].as_ptr().add(i) as *const __m256i);
        let wt = _mm256_loadu_si256(NETWORK.output_weights[bucket].as_ptr().add(1024 + i) as *const __m256i);
        let ul = _mm256_and_si256(u, mask127);
        let tl = _mm256_and_si256(t, mask127);
        // 7-bit squares fit signed i16; restore the high-bit contribution in i32.
        let usq16 = _mm256_mullo_epi16(ul, ul);
        let tsq16 = _mm256_mullo_epi16(tl, tl);
        let uh = _mm256_srli_epi16(u, 7);
        let th = _mm256_srli_epi16(t, 7);
        let uc = _mm256_add_epi16(_mm256_slli_epi16(ul, 1), highbit);
        let tc = _mm256_add_epi16(_mm256_slli_epi16(tl, 1), highbit);
        let uh_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(uh));
        let uh_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(uh, 1));
        let th_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(th));
        let th_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(th, 1));
        let uc_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(uc));
        let uc_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(uc, 1));
        let tc_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(tc));
        let tc_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(tc, 1));
        let wu_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(wu));
        let wu_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(wu, 1));
        let wt_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(wt));
        let wt_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(wt, 1));
        // madd handles the low 7-bit squares (which fit i16) as pairwise
        // products; the high-bit correction is widened and accumulated in i32.
        total = _mm256_add_epi32(total, _mm256_madd_epi16(usq16, wu));
        total = _mm256_add_epi32(total, _mm256_madd_epi16(tsq16, wt));
        let ucorr_lo = _mm256_slli_epi32(_mm256_mullo_epi32(uh_lo, uc_lo), 7);
        let ucorr_hi = _mm256_slli_epi32(_mm256_mullo_epi32(uh_hi, uc_hi), 7);
        let tcorr_lo = _mm256_slli_epi32(_mm256_mullo_epi32(th_lo, tc_lo), 7);
        let tcorr_hi = _mm256_slli_epi32(_mm256_mullo_epi32(th_hi, tc_hi), 7);
        total = _mm256_add_epi32(total, _mm256_mullo_epi32(ucorr_lo, wu_lo));
        total = _mm256_add_epi32(total, _mm256_mullo_epi32(ucorr_hi, wu_hi));
        total = _mm256_add_epi32(total, _mm256_mullo_epi32(tcorr_lo, wt_lo));
        total = _mm256_add_epi32(total, _mm256_mullo_epi32(tcorr_hi, wt_hi));
    }
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, total);
    lanes.iter().sum()
}

// --- NNUE Evaluation with Buckets ---
#[inline]
unsafe fn evaluate_nnue(board: &Board) -> i32 {
    let output_bucket = ((board.all_occ.count_ones() as usize).saturating_sub(2) / 4).min(7);
    let (us_acc, them_acc) = if board.side == Color::White {
        (&board.white_accumulator, &board.black_accumulator)
    } else {
        (&board.black_accumulator, &board.white_accumulator)
    };

    let mut sum = 0i32;
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            sum = evaluate_nnue_avx2(us_acc, them_acc, output_bucket);
        } else {
            for i in 0..1024 {
                let vu = us_acc.vals[i].clamp(0, 255) as i32;
                let vt = them_acc.vals[i].clamp(0, 255) as i32;
                sum += vu * vu * NETWORK.output_weights[output_bucket][i] as i32;
                sum += vt * vt * NETWORK.output_weights[output_bucket][1024 + i] as i32;
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        for i in 0..1024 {
            let vu = us_acc.vals[i].clamp(0, 255) as i32;
            let vt = them_acc.vals[i].clamp(0, 255) as i32;
            sum += vu * vu * NETWORK.output_weights[output_bucket][i] as i32;
            sum += vt * vt * NETWORK.output_weights[output_bucket][1024 + i] as i32;
        }
    }

    let biased_sum = sum as i64 + NETWORK.output_bias[output_bucket] as i64 * 255;
    let raw_eval = biased_sum * 250 / (255 * 255 * 64);
    let mut score = raw_eval as i32;

    let my_queens = board.pieces[board.side as usize][Piece::Queen as usize].count_ones() as i32;
    let their_queens = board.pieces[board.side.flip() as usize][Piece::Queen as usize].count_ones() as i32;
    if my_queens < their_queens {
        score -= 75;
    }

    score
}

#[inline]
fn evaluate(board: &Board, _tables: &AttackTables, _alpha: i32, _beta: i32) -> i32 {
    unsafe { evaluate_nnue(board) }
}

// --- Search Helpers & Ordering ---
#[inline]
fn mvv_lva(attacker: Piece, victim: Piece) -> i32 {
    let v_idx = victim as usize;
    let a_idx = attacker as usize;
    let v_val = if v_idx < 6 { PIECE_VALUES[v_idx] } else { 0 };
    let a_val = if a_idx < 6 { PIECE_VALUES[a_idx] } else { 0 };
    v_val * 6 - a_val
}

// Least-valuable-attacker SEE with slider x-rays revealed as occupancy changes.
#[inline]
fn attackers_to(board: &Board, sq: usize, occ: u64, side: Color, tables: &AttackTables) -> u64 {
    let c = side as usize;
    let pawns = tables.pawn[side.flip() as usize][sq] & board.pieces[c][Piece::Pawn as usize];
    let knights = tables.knight[sq] & board.pieces[c][Piece::Knight as usize];
    let kings = tables.king[sq] & board.pieces[c][Piece::King as usize];
    let bishops = bishop_attacks(sq, occ) & (board.pieces[c][Piece::Bishop as usize] | board.pieces[c][Piece::Queen as usize]);
    let rooks = rook_attacks(sq, occ) & (board.pieces[c][Piece::Rook as usize] | board.pieces[c][Piece::Queen as usize]);
    pawns | knights | kings | bishops | rooks
}

fn see_ge(board: &Board, m: Move, threshold: i32, tables: &AttackTables) -> bool {
    if !m.is_capture() && !m.is_promotion() { return 0 >= threshold; }
    let from = m.from();
    let to = m.to();
    let us = board.side;
    let them = us.flip();
    let moving = board.mailbox[from];
    let captured = if m.flags() == Move::EP_CAPTURE { Piece::Pawn } else { board.mailbox[to] };
    let captured_value = if (captured as usize) < 6 { PIECE_VALUES[captured as usize] } else { 0 };
    let promotion_gain = if m.is_promotion() { PIECE_VALUES[m.promo_piece() as usize] - PIECE_VALUES[Piece::Pawn as usize] } else { 0 };
    let mut gain = [0i32; 32];
    gain[0] = captured_value + promotion_gain;
    let mut depth = 0usize;
    let mut occ = board.all_occ & !(1u64 << from);
    if m.flags() == Move::EP_CAPTURE {
        let cap_sq = if us == Color::White { to - 8 } else { to + 8 };
        occ &= !(1u64 << cap_sq);
    } else {
        occ &= !(1u64 << to);
    }
    occ |= 1u64 << to;
    let mut side = them;
    let mut victim_value = if m.is_promotion() { PIECE_VALUES[m.promo_piece() as usize] } else { PIECE_VALUES[moving as usize] };
    loop {
        let attackers = attackers_to(board, to, occ, side, tables);
        if attackers == 0 { break; }
        let mut chosen = None;
        let mut chosen_piece = Piece::None;
        for p in [Piece::Pawn, Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen, Piece::King] {
            let candidates = attackers & board.pieces[side as usize][p as usize] & occ;
            if candidates != 0 {
                chosen = Some(candidates.trailing_zeros() as usize);
                chosen_piece = p;
                break;
            }
        }
        let Some(attacker_sq) = chosen else { break; };
        depth += 1;
        if depth >= 30 { break; }
        gain[depth] = victim_value - gain[depth - 1];
        occ &= !(1u64 << attacker_sq);
        victim_value = PIECE_VALUES[chosen_piece as usize];
        side = side.flip();
    }
    while depth > 0 {
        gain[depth - 1] = -(-gain[depth - 1]).max(gain[depth]);
        depth -= 1;
    }
    gain[0] >= threshold
}

#[inline]
fn cont_index(prev_piece: usize, prev_to: usize, piece: usize, to: usize) -> usize {
    (((prev_piece * 64 + prev_to) * 6 + piece) * 64) + to
}

// --- Search Engine State & Parameters ---
struct SearchState {
    nodes: u64,
    global_nodes: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    tables: Arc<AttackTables>,
    zobrist: Arc<Zobrist>,
    tt: Arc<TranspositionTable>,
    history: [[i32; 64]; 6],
    countermove: [[Option<Move>; 64]; 6],
    cont_history: Vec<i32>, // [prev_piece][prev_to][piece][to]
    previous_moves: [Option<Move>; 128],
    excluded_moves: [Option<Move>; 128],
    game_history: Vec<u64>,
    position_history: [u64; 128],
    skip_repetition: bool,
    root_iter_best_move: Option<Move>,
    pv_table: [[Move; 128]; 128],
    pv_length: [usize; 128],
    killers: [[Option<Move>; 2]; 128],
    eval_stack: [i32; 128],
    start_time: Instant,
    time_limit: Duration,
    is_movetime: bool,
    max_depth: i32,
    node_limit: u64,
}

impl SearchState {
    #[inline]
    fn check_stop(&mut self) -> bool {
        self.nodes += 1;
        if self.nodes >= 1024 {
            self.global_nodes.fetch_add(self.nodes, Ordering::Relaxed);
            self.nodes = 0;
            if self.stop.load(Ordering::Relaxed) {
                return true;
            }
            let elapsed = self.start_time.elapsed();
            let limit = self.time_limit.saturating_sub(Duration::from_millis(50));
            if !self.is_movetime && elapsed >= limit {
                self.stop.store(true, Ordering::Relaxed);
                return true;
            }
            if self.node_limit > 0
                && self.global_nodes.load(Ordering::Relaxed) >= self.node_limit
            {
                self.stop.store(true, Ordering::Relaxed);
                return true;
            }
        }
        false
    }

    #[inline]
    fn flush_nodes(&mut self) {
        if self.nodes > 0 {
            self.global_nodes.fetch_add(self.nodes, Ordering::Relaxed);
            self.nodes = 0;
        }
    }
}

// Repetition detection checks both the played game and the current search path.
// The current root key is the final game_history entry, so it is excluded from
// the prior-game scan to avoid counting the current position twice.
#[inline]
fn is_repetition(board: &Board, ply: i32, state: &SearchState) -> bool {
    if ply <= 0 || state.skip_repetition { return false; }
    let key = board.zobrist_key;
    let path_end = (ply as usize).min(state.position_history.len());
    if state.position_history[..path_end].iter().any(|&old| old == key) {
        return true;
    }
    let prior_game_len = state.game_history.len().saturating_sub(1);
    state.game_history[..prior_game_len].iter().any(|&old| old == key)
}

// Quiescence Search with legal check evasions and no stand-pat while in check.
fn quiescence(board: &Board, mut alpha: i32, beta: i32, ply: i32, state: &mut SearchState) -> i32 {
    if ply > 0 && is_repetition(board, ply, state) { return 0; }
    if (ply as usize) < state.position_history.len() {
        state.position_history[ply as usize] = board.zobrist_key;
    }
    if state.check_stop() { return 0; }

    let us_idx = board.side as usize;
    let in_check = board.is_square_attacked(
        board.pieces[us_idx][Piece::King as usize].trailing_zeros() as usize,
        board.side.flip(),
        &state.tables,
    );

    // At the hard ply cap, still resolve check rather than stand pat: search
    // every legal evasion and statically evaluate the resulting positions.
    if ply >= 120 {
        if !in_check { return evaluate(board, &state.tables, alpha, beta); }
        let mut evasions = ScoredMoveList::new();
        board.generate_pseudo_legal(&state.tables, &mut evasions);
        let mut best = -INF;
        let mut legal = 0;
        for i in 0..evasions.count {
            if let Some(child) = board.make_move(evasions.moves[i], &state.tables, &state.zobrist) {
                legal += 1;
                best = best.max(-evaluate(&child, &state.tables, -INF, INF));
            }
        }
        return if legal == 0 { -MATE_VALUE + ply } else { best };
    }

    let mut best_score = -INF;
    if !in_check {
        let stand_pat = evaluate(board, &state.tables, alpha, beta);
        if stand_pat >= beta { return beta; }
        if stand_pat > alpha { alpha = stand_pat; }
        best_score = stand_pat;
    }

    let tt_move = state.tt.probe_move(board.zobrist_key);
    let mut moves = ScoredMoveList::new();
    board.generate_pseudo_legal(&state.tables, &mut moves);

    let mut i = 0;
    while i < moves.count {
        let m = moves.moves[i];
        let tactical = m.is_capture() || m.is_promotion();
        if !in_check && !tactical {
            moves.count -= 1;
            moves.moves[i] = moves.moves[moves.count];
            moves.scores[i] = moves.scores[moves.count];
            continue;
        }
        if Some(m) == tt_move {
            moves.scores[i] = 1_000_000;
        } else if tactical {
            let see_good = in_check || see_ge(board, m, 0, &state.tables);
            let attacker = board.mailbox[m.from()];
            let victim = if m.flags() == Move::EP_CAPTURE { Piece::Pawn } else { board.mailbox[m.to()] };
            moves.scores[i] = if see_good { 10000 + mvv_lva(attacker, victim) } else { -100000 };
        } else {
            moves.scores[i] = 0;
        }
        i += 1;
    }

    let mut legal_moves = 0usize;
    let mut idx = 0;
    while let Some((m, _score)) = moves.pick_best(idx) {
        idx += 1;
        if !in_check && Some(m) != tt_move && !see_ge(board, m, 0, &state.tables) { continue; }
        if let Some(next_board) = board.make_move(m, &state.tables, &state.zobrist) {
            legal_moves += 1;
            let score = -quiescence(&next_board, -beta, -alpha, ply + 1, state);
            if state.stop.load(Ordering::Relaxed) { return 0; }
            if score > best_score { best_score = score; }
            if score >= beta { return beta; }
            if score > alpha { alpha = score; }
        }
    }

    if in_check && legal_moves == 0 { return -MATE_VALUE + ply; }
    if in_check { best_score.max(alpha) } else { alpha }
}

// Negamax with Alpha-Beta, PVS, Dynamic NMP, RFP, Razoring, Logarithmic LMR, Singular Extensions, LMP
fn negamax(board: &Board, mut depth: i32, mut alpha: i32, mut beta: i32, ply: i32, cut_node: bool, is_pv: bool, state: &mut SearchState) -> i32 {
    if ply > 0 && is_repetition(board, ply, state) { return 0; }
    if (ply as usize) < state.position_history.len() {
        state.position_history[ply as usize] = board.zobrist_key;
    }
    if ply >= 120 {
        return evaluate(board, &state.tables, alpha, beta);
    }
    if state.check_stop() { return 0; }

    let us_idx = board.side as usize;
    let in_check = board.is_square_attacked(board.pieces[us_idx][Piece::King as usize].trailing_zeros() as usize, board.side.flip(), &state.tables);

    if (ply as usize) < 128 {
        state.pv_length[ply as usize] = 0;
    }

    if depth <= 0 {
        return quiescence(board, alpha, beta, ply, state);
    }

    let zob_key = board.zobrist_key;
    let (mut tt_move, mut tt_score_opt, tt_depth, tt_flag) = state.tt.probe(zob_key, depth, &mut alpha, &mut beta, ply);
    if state.excluded_moves[ply as usize].is_some() {
        tt_move = None;
        tt_score_opt = None;
    }
    if depth >= 4 && tt_move.is_none() { depth -= 1; }
    if let Some(score) = tt_score_opt {
        if ply >= 2 {
            return score;
        }
    }

    let static_eval = evaluate(board, &state.tables, alpha, beta);

    if (ply as usize) < 128 {
        state.eval_stack[ply as usize] = static_eval;
    }

    let improving = !in_check && ply >= 2 && (ply as usize) < 128 && static_eval > state.eval_stack[(ply - 2) as usize];

    // ProbCut: verify tactical candidates against a raised beta bound.
    if !is_pv && depth >= 5 && !in_check && beta.abs() < MATE_VALUE - 100 {
        let prob_beta = beta + 250;
        let mut tactical = ScoredMoveList::new();
        board.generate_pseudo_legal(&state.tables, &mut tactical);
        for j in 0..tactical.count {
            let m = tactical.moves[j];
            if m.is_capture() && see_ge(board, m, prob_beta - static_eval, &state.tables) {
                tactical.scores[j] = 100000 + mvv_lva(board.mailbox[m.from()], board.mailbox[m.to()]);
            } else { tactical.scores[j] = -100000; }
        }
        let mut j = 0;
        while let Some((m, sc)) = tactical.pick_best(j) {
            j += 1;
            if sc < 0 { break; }
            if let Some(nb) = board.make_move(m, &state.tables, &state.zobrist) {
                let pc = -negamax(&nb, depth - 4, -prob_beta, -prob_beta + 1, ply + 1, true, false, state);
                if state.stop.load(Ordering::Relaxed) { return 0; }
                if pc >= prob_beta { return prob_beta; }
            }
        }
    }

    // 3. Reverse Futility Pruning (RFP) & Razoring (Non-PV nodes)
    if !is_pv && !in_check && beta < MATE_BOUND && alpha > -MATE_BOUND {
        let rfp_margin = if improving { 75 } else { 65 };
        // RFP
        if depth <= 8 && static_eval - rfp_margin * depth >= beta {
            return static_eval;
        }
        // Razoring
        if depth <= 2 && static_eval + 300 * depth <= alpha {
            let q_eval = quiescence(board, alpha, beta, ply, state);
            if q_eval <= alpha {
                return q_eval;
            }
        }
    }

    // 2. Dynamic Null Move Pruning (NMP)
    let has_non_pawn_material = (board.pieces[us_idx][Piece::Knight as usize]
        | board.pieces[us_idx][Piece::Bishop as usize]
        | board.pieces[us_idx][Piece::Rook as usize]
        | board.pieces[us_idx][Piece::Queen as usize]) != 0;

    if !is_pv && !in_check && depth >= 3 && has_non_pawn_material && static_eval >= beta {
        let r = 3 + depth / 4 + ((static_eval - beta) / 200).min(3);
        let mut null_board = board.clone();
        null_board.side = null_board.side.flip();
        if let Some(ep) = null_board.ep_sq {
            null_board.zobrist_key ^= state.zobrist.ep_keys[ep];
            null_board.ep_sq = None;
        }
        null_board.zobrist_key ^= state.zobrist.side_key;
        let old_skip_repetition = state.skip_repetition;
        state.skip_repetition = true;
        let score = -negamax(&null_board, depth - 1 - r, -beta, -beta + 1, ply + 1, !cut_node, false, state);
        state.skip_repetition = old_skip_repetition;
        if state.stop.load(Ordering::Relaxed) {
            return 0;
        }
        if score >= beta {
            return beta;
        }
    }

    // Singular extension is capped at +1 ply; omit the expensive second
    // verification that previously allowed sharp lines to grow explosively.
    let check_extension = if in_check && ply < depth.saturating_mul(2) { 1 } else { 0 };
    let mut singular_extension = 0;
    if depth >= 8 && tt_move.is_some() && tt_depth >= depth - 3 && tt_flag != 1 {
        let bm = tt_move.unwrap();
        let tt_score = tt_score_opt.unwrap_or(static_eval);
        let singular_beta = tt_score - 2 * depth;
        let singular_depth = (depth - 1) / 2;
        if singular_beta >= beta { return singular_beta; }
        state.excluded_moves[ply as usize] = Some(bm);
        let verification = negamax(board, singular_depth, singular_beta - 1, singular_beta, ply, cut_node, false, state);
        state.excluded_moves[ply as usize] = None;
        if state.stop.load(Ordering::Relaxed) { return 0; }
        if verification < singular_beta { singular_extension = 1; }
    }

    let mut moves = ScoredMoveList::new();
    board.generate_pseudo_legal(&state.tables, &mut moves);

    let killer1 = if (ply as usize) < 128 { state.killers[ply as usize][0] } else { None };
    let killer2 = if (ply as usize) < 128 { state.killers[ply as usize][1] } else { None };

    for i in 0..moves.count {
        let m = moves.moves[i];
        if Some(m) == state.excluded_moves[ply as usize] { moves.scores[i] = -200000; continue; }
        if Some(m) == tt_move {
            moves.scores[i] = 1_000_000;
        } else if m.is_capture() {
            let attacker = board.mailbox[m.from()];
            let victim = if m.flags() == Move::EP_CAPTURE { Piece::Pawn } else { board.mailbox[m.to()] };
            let see_good = see_ge(board, m, 0, &state.tables);
            moves.scores[i] = if see_good { 10000 + mvv_lva(attacker, victim) } else { -50000 + mvv_lva(attacker, victim) };
        } else if Some(m) == killer1 {
            moves.scores[i] = 9000;
        } else if Some(m) == killer2 {
            moves.scores[i] = 8900;
        } else {
            let piece = board.mailbox[m.from()];
            let p_idx = piece as usize;
            if p_idx < 6 {
                let mut quiet_score = state.history[p_idx][m.to()];
                if ply > 0 {
                    if let Some(prev) = state.previous_moves[(ply - 1) as usize] {
                        let pp = board.mailbox[prev.to()] as usize;
                        if pp < 6 {
                            quiet_score += state.cont_history[cont_index(pp, prev.to(), p_idx, m.to())];
                            if state.countermove[pp][prev.to()] == Some(m) { quiet_score += 12000; }
                        }
                    }
                }
                moves.scores[i] = quiet_score;
            } else {
                moves.scores[i] = 0;
            }
        }
    }

    let mut best_score = -INF;
    let mut best_move = None;
    // Kept separately for the root iteration; only published after the
    // complete root move loop finishes without a stop request.
    let mut iter_best_move = None;
    let mut moves_searched = 0;
    let mut quiet_moves_seen = 0;
    let mut tt_flag_type = 1; // UpperBound

    let mut idx = 0;
    while let Some((m, _)) = moves.pick_best(idx) {
        idx += 1;
        if Some(m) == state.excluded_moves[ply as usize] { continue; }
        let is_cap = m.is_capture();
        let is_promo = m.is_promotion();
        if is_cap && Some(m) != tt_move && depth <= 6 && !see_ge(board, m, -90 * depth, &state.tables) { continue; }

        if !is_pv && !in_check && Some(m) != tt_move && !is_cap && !is_promo {
            // Late Move Pruning (LMP)
            let lmp_threshold = (3 + depth * depth) / if improving { 1 } else { 2 };
            if depth <= 6 && quiet_moves_seen > lmp_threshold {
                continue;
            }
            // Quiet Futility Pruning
            if depth <= 5 && static_eval + 110 * depth <= alpha {
                continue;
            }
        }

        let next_board = match board.make_move(m, &state.tables, &state.zobrist) {
            Some(b) => b,
            None => continue,
        };

        if !is_cap && !is_promo {
            quiet_moves_seen += 1;
        }
        if (ply as usize) < 128 { state.previous_moves[ply as usize] = Some(m); }

        moves_searched += 1;
        let mut score;

        let move_extension = check_extension + if Some(m) == tt_move { singular_extension } else { 0 };
        let new_depth = depth - 1 + move_extension;

        if moves_searched == 1 {
            score = -negamax(&next_board, new_depth, -beta, -alpha, ply + 1, false, is_pv, state);
        } else {
            let mut reduction = 0;
            if depth >= 3 && moves_searched >= 3 && !in_check && !is_cap && !is_promo {
                let mut lmr = (0.85 + (depth as f32).ln() * (moves_searched as f32).ln() / 1.95) as i32;
                if !is_pv { lmr += 1; }
                if cut_node { lmr += 1; }
                if !improving { lmr += 1; }
                if Some(m) == killer1 || Some(m) == killer2 { lmr -= 1; }
                let moving_piece = board.mailbox[m.from()] as usize;
                if moving_piece < 6 {
                    let mut quiet_score = state.history[moving_piece][m.to()];
                    if ply > 0 {
                        if let Some(prev) = state.previous_moves[(ply - 1) as usize] {
                            let pp = board.mailbox[prev.to()] as usize;
                            if pp < 6 { quiet_score += state.cont_history[cont_index(pp, prev.to(), moving_piece, m.to())]; }
                        }
                    }
                    lmr -= (quiet_score / 8192).clamp(-2, 2);
                }
                // Reduce the computed LMR amount by one ply to test less-aggressive pruning.
                lmr -= LMR_REDUCTION_OFFSET;
                reduction = lmr.clamp(0, new_depth - 1);
            }
            score = -negamax(&next_board, new_depth - reduction, -alpha - 1, -alpha, ply + 1, true, false, state);
            if score > alpha && (reduction > 0 || score < beta) {
                score = -negamax(&next_board, new_depth, -beta, -alpha, ply + 1, false, is_pv, state);
            }
        }

        if state.stop.load(Ordering::Relaxed) {
            return 0;
        }

        if score > best_score {
            best_score = score;
            best_move = Some(m);
            if (ply as usize) < 128 {
                state.pv_table[ply as usize][0] = m;
                let child_len = if (ply as usize + 1) < 128 { state.pv_length[ply as usize + 1] } else { 0 };
                let copy_len = child_len.min(127);
                for j in 0..copy_len {
                    state.pv_table[ply as usize][j + 1] = state.pv_table[ply as usize + 1][j];
                }
                state.pv_length[ply as usize] = copy_len + 1;
            }
            if ply == 0 {
                iter_best_move = Some(m);
            }
        }

        if score > alpha {
            alpha = score;
            tt_flag_type = 0; // Exact
            if score >= beta {
                tt_flag_type = 2; // LowerBound
                if !is_cap {
                    if (ply as usize) < 128 {
                        state.killers[ply as usize][1] = state.killers[ply as usize][0];
                        state.killers[ply as usize][0] = Some(m);
                    }
                    let moving_piece = board.mailbox[m.from()];
                    let p_idx = moving_piece as usize;
                    if p_idx < 6 {
                        let bonus = depth * depth;
                        let hist = &mut state.history[p_idx][m.to()];
                        *hist += bonus - *hist * bonus.abs() / 16384;
                        if ply > 0 {
                            if let Some(prev) = state.previous_moves[(ply - 1) as usize] {
                                let pp = board.mailbox[prev.to()] as usize;
                                if pp < 6 {
                                    state.countermove[pp][prev.to()] = Some(m);
                                    let ci = cont_index(pp, prev.to(), p_idx, m.to());
                                    let ch = &mut state.cont_history[ci];
                                    *ch += bonus - *ch * bonus.abs() / 16384;
                                }
                            }
                        }
                    }
                }
                break;
            }
        }
    }

    if moves_searched == 0 {
        // A pruning rule may have skipped every legal move. Do not confuse
        // that with stalemate; and an excluded-move singular search is not a
        // real game node either.
        if state.excluded_moves[ply as usize].is_some() { return alpha; }
        if in_check { return -MATE_VALUE + ply; }
        let mut has_legal_move = false;
        for i in 0..moves.count {
            if board.make_move(moves.moves[i], &state.tables, &state.zobrist).is_some() {
                has_legal_move = true;
                break;
            }
        }
        return if has_legal_move { alpha } else { 0 };
    }

    if ply == 0 && !state.stop.load(Ordering::Relaxed) {
        state.root_iter_best_move = iter_best_move;
    }
    if state.excluded_moves[ply as usize].is_none() {
        state.tt.store(zob_key, depth, best_score, tt_flag_type, best_move.unwrap_or(Move(0)), ply);
    }
    best_score
}

// Iterative Deepening Search Loop with Aspiration Windows and Non-Root Thread Depth Offset
fn search_root(board: &Board, state: &mut SearchState, thread_id: usize) -> Option<Move> {
    let mut best_move = None;
    let mut prev_score = 0;

    // Root-only diagnostics: compare completed iterations to see whether
    // the principal decision is stabilising as search depth increases.
    let mut diag_prev_move: Option<String> = None;
    let mut diag_prev_score: Option<i32> = None;
    let mut diag_prev_pv: Option<String> = None;

    let mut depth = 1i32;
    while depth <= state.max_depth {
        let search_depth = if (thread_id % 2 == 1) && (depth % 2 == 0) {
            depth + 1
        } else {
            depth
        };
        if search_depth > state.max_depth {
            break;
        }

        if state.stop.load(Ordering::Relaxed) {
            break;
        }

        let mut alpha = -INF;
        let mut beta = INF;
        let mut score;

        if search_depth >= 4 {
            let delta = 25;
            alpha = (prev_score - delta).max(-INF);
            beta = (prev_score + delta).min(INF);

            state.root_iter_best_move = None;
            score = negamax(board, search_depth, alpha, beta, 0, false, true, state);

            if !state.stop.load(Ordering::Relaxed) && (score <= alpha || score >= beta) {
                alpha = -INF;
                beta = INF;
                state.root_iter_best_move = None;
                score = negamax(board, search_depth, alpha, beta, 0, false, true, state);
            }
        } else {
            state.root_iter_best_move = None;
            score = negamax(board, search_depth, alpha, beta, 0, false, true, state);
        }

        if state.stop.load(Ordering::Relaxed) && search_depth > 1 {
            break;
        }

        let timed_out = state.stop.load(Ordering::Relaxed);

        // Publish this depth's root move only after the entire iteration has
        // completed. An interrupted root loop leaves the previous depth intact.
        if !timed_out {
            if let Some(iter_move) = state.root_iter_best_move {
                best_move = Some(iter_move);
            }
            prev_score = score;
        }

        if timed_out && search_depth > 1 {
            break;
        }

        // All six Lazy SMP workers continue iterative deepening until the
        // shared stop flag is raised. The worker that reaches its hard
        // deadline raises the flag; other workers then finish their current
        // node and exit through the normal stop path.

        if thread_id == 0 {
            state.flush_nodes();
            let elapsed = state.start_time.elapsed().as_millis();
            let total_nodes = state.global_nodes.load(Ordering::Relaxed);
            let nps = if elapsed > 0 { (total_nodes as u128 * 1000 / elapsed) as u64 } else { 0 };
            let pv = {
                let len = state.pv_length[0].min(128);
                (0..len)
                    .map(|i| state.pv_table[0][i].to_uci())
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            println!("info depth {} score cp {} nodes {} time {} nps {} pv {}", search_depth, score, total_nodes, elapsed, nps, pv);

            let pv_moves: Vec<&str> = pv.split_whitespace().collect();
            let current_move = pv_moves.first().copied().unwrap_or("-").to_string();
            let move_changed = diag_prev_move
                .as_ref()
                .map_or(false, |previous| previous != &current_move);
            let score_delta = diag_prev_score.map_or(0, |previous| score - previous);
            let common_pv = diag_prev_pv.as_ref().map_or(0, |previous| {
                previous
                    .split_whitespace()
                    .zip(pv_moves.iter().copied())
                    .take_while(|(a, b)| a == b)
                    .count()
            });
            let pv_changed = diag_prev_pv.as_ref().map_or(false, |previous| previous != &pv);

            println!(
                "info string time_diag depth {} move {} move_changed {} score_delta {} pv_changed {} common_pv {} pv_len {} elapsed_ms {}",
                search_depth,
                current_move,
                move_changed,
                score_delta,
                pv_changed,
                common_pv,
                pv_moves.len(),
                elapsed
            );

            diag_prev_move = Some(current_move);
            diag_prev_score = Some(score);
            diag_prev_pv = Some(pv);
        }

        if timed_out {
            break;
        }
        if search_depth >= state.max_depth {
            state.stop.store(true, Ordering::Relaxed);
            break;
        }

        depth += 1;
    }

    state.flush_nodes();

    if best_move.is_none() {
        let mut moves = ScoredMoveList::new();
        board.generate_pseudo_legal(&state.tables, &mut moves);
        for i in 0..moves.count {
            let m = moves.moves[i];
            if board.make_move(m, &state.tables, &state.zobrist).is_some() {
                best_move = Some(m);
                break;
            }
        }
    }

    best_move
}

// Legal perft diagnostic: make_move filters pseudo-legal moves that leave
// the moving side's king attacked. Standard start-position perft(5) is 4,865,609.
fn perft(board: &Board, depth: u32, tables: &AttackTables, zobrist: &Zobrist) -> u64 {
    if depth == 0 { return 1; }
    let mut moves = ScoredMoveList::new();
    board.generate_pseudo_legal(tables, &mut moves);
    let mut nodes = 0u64;
    for i in 0..moves.count {
        if let Some(next) = board.make_move(moves.moves[i], tables, zobrist) {
            nodes += perft(&next, depth - 1, tables, zobrist);
        }
    }
    nodes
}

// --- UCI Engine Controller ---
struct UciEngine {
    board: Board,
    game_history: Vec<u64>,
    zobrist: Arc<Zobrist>,
    tables: Arc<AttackTables>,
    tt: Arc<TranspositionTable>,
    stop_flag: Arc<AtomicBool>,
    global_nodes: Arc<AtomicU64>,
    threads: usize,
}

impl UciEngine {
    fn new() -> Self {
        let zobrist = Arc::new(Zobrist::new());
        let tables = Arc::new(AttackTables::new());
        let tt = Arc::new(TranspositionTable::new());
        let board = Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", &zobrist).unwrap();
        UciEngine {
            game_history: vec![board.zobrist_key],
            board,
            zobrist,
            tables,
            tt,
            stop_flag: Arc::new(AtomicBool::new(false)),
            global_nodes: Arc::new(AtomicU64::new(0)),
            threads: 6,
        }
    }

    fn run(&mut self) {
        let stdin = io::stdin();
        let mut lines = stdin.lock().lines();

        while let Some(Ok(line)) = lines.next() {
            let tokens: Vec<&str> = line.split_whitespace().collect();
            if tokens.is_empty() {
                continue;
            }

            match tokens[0] {
                "uci" => {
                    println!("id name Hornet");
                    println!("id author Rust Coder");
                    println!("option name Threads type spin default 6 min 1 max 6");
                    println!("uciok");
                }
                "setoption" => {
                    if tokens.len() >= 5
                        && tokens[1].eq_ignore_ascii_case("name")
                        && tokens[2].eq_ignore_ascii_case("Threads")
                        && tokens[3].eq_ignore_ascii_case("value")
                    {
                        if let Ok(value) = tokens[4].parse::<usize>() {
                            self.threads = value.clamp(1, 6);
                        }
                    }
                }
                "isready" => {
                    println!("readyok");
                }
                "ucinewgame" => {
                    self.tt.clear();
                    self.board = Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", &self.zobrist).unwrap();
                    self.game_history.clear();
                    self.game_history.push(self.board.zobrist_key);
                }
                "position" => {
                    let mut idx = 1;
                    self.game_history.clear();
                    if idx < tokens.len() {
                        if tokens[idx] == "startpos" {
                            self.board = Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", &self.zobrist).unwrap();
                            idx += 1;
                        } else if tokens[idx] == "fen" {
                            idx += 1;
                            let mut fen_parts = Vec::new();
                            while idx < tokens.len() && tokens[idx] != "moves" {
                                fen_parts.push(tokens[idx]);
                                idx += 1;
                            }
                            let fen = fen_parts.join(" ");
                            if let Ok(b) = Board::from_fen(&fen, &self.zobrist) {
                                self.board = b;
                            }
                        }
                    }

                    self.game_history.push(self.board.zobrist_key);
                    if idx < tokens.len() && tokens[idx] == "moves" {
                        idx += 1;
                        while idx < tokens.len() {
                            let m_str = tokens[idx];
                            let mut moves = ScoredMoveList::new();
                            self.board.generate_pseudo_legal(&self.tables, &mut moves);
                            for i in 0..moves.count {
                                let m = moves.moves[i];
                                if m.to_uci() == m_str {
                                    if let Some(next_b) = self.board.make_move(m, &self.tables, &self.zobrist) {
                                        self.board = next_b;
                                        self.game_history.push(self.board.zobrist_key);
                                        break;
                                    }
                                }
                            }
                            idx += 1;
                        }
                    }
                }
                "go" => {
                    let mut wtime = 0u64;
                    let mut btime = 0u64;
                    let mut winc = 0u64;
                    let mut binc = 0u64;
                    let mut movetime = 10000u64;
                    let mut is_movetime = false;
                    let mut max_depth = 64i32;
                    let mut node_limit = 0u64;
                    let mut i = 1;
                    while i < tokens.len() {
                        match tokens[i] {
                            "depth" => {
                                if i + 1 < tokens.len() {
                                    if let Ok(d) = tokens[i + 1].parse::<i32>() {
                                        max_depth = d.clamp(1, 64);
                                    }
                                }
                            }
                            "nodes" => {
                                if i + 1 < tokens.len() {
                                    if let Ok(n) = tokens[i + 1].parse::<u64>() {
                                        node_limit = n;
                                    }
                                }
                            }
                            "movetime" => {
                                if i + 1 < tokens.len() {
                                    if let Ok(t) = tokens[i+1].parse::<u64>() {
                                        movetime = t;
                                        is_movetime = true;
                                    }
                                }
                            }
                            "wtime" => {
                                if i + 1 < tokens.len() {
                                    if let Ok(t) = tokens[i+1].parse::<u64>() {
                                        wtime = t;
                                    }
                                }
                            }
                            "btime" => {
                                if i + 1 < tokens.len() {
                                    if let Ok(t) = tokens[i+1].parse::<u64>() {
                                        btime = t;
                                    }
                                }
                            }
                            "winc" => {
                                if i + 1 < tokens.len() {
                                    if let Ok(t) = tokens[i+1].parse::<u64>() {
                                        winc = t;
                                    }
                                }
                            }
                            "binc" => {
                                if i + 1 < tokens.len() {
                                    if let Ok(t) = tokens[i+1].parse::<u64>() {
                                        binc = t;
                                    }
                                }
                            }
                            _ => {}
                        }
                        i += 1;
                    }

                    let fixed_limit = max_depth < 64 || node_limit > 0;
                    if !is_movetime && !fixed_limit {
                        let (t, inc) = if self.board.side == Color::White {
                            (wtime, winc)
                        } else {
                            (btime, binc)
                        };
                        if t > 0 {
                            movetime = (t / 18 + inc * 4 / 5).max(50).min(t.saturating_sub(40));
                        }
                    }
                    if is_movetime && !fixed_limit { movetime = movetime.saturating_sub(25); }

                    self.stop_flag.store(false, Ordering::Relaxed);
                    self.global_nodes.store(0, Ordering::Relaxed);
                    let search_start = Instant::now();

                    let stop_clone = Arc::clone(&self.stop_flag);
                    let tt_clone = Arc::clone(&self.tt);
                    let board_clone = self.board.clone();
                    let tables_clone = Arc::clone(&self.tables);
                    let zobrist_clone = Arc::clone(&self.zobrist);
                    let nodes_clone = Arc::clone(&self.global_nodes);
                    let game_history_clone = self.game_history.clone();

                    let mut handles = vec![];
                    for thread_id in 0..self.threads {
                        let stop_c = Arc::clone(&stop_clone);
                        let tt_c = Arc::clone(&tt_clone);
                        let b_c = board_clone.clone();
                        let t_c = Arc::clone(&tables_clone);
                        let z_c = Arc::clone(&zobrist_clone);
                        let n_c = Arc::clone(&nodes_clone);
                        let gh_c = game_history_clone.clone();

                        let handle = thread::spawn(move || {
                            let mut state = SearchState {
                                nodes: 0,
                                global_nodes: n_c,
                                stop: stop_c,
                                tables: t_c,
                                zobrist: z_c,
                                tt: tt_c,
                                history: [[0; 64]; 6],
                                countermove: [[None; 64]; 6],
                                cont_history: vec![0; 6 * 64 * 6 * 64],
                                previous_moves: [None; 128],
                                excluded_moves: [None; 128],
                                game_history: gh_c,
                                position_history: [0; 128],
                                skip_repetition: false,
                                root_iter_best_move: None,
                                pv_table: [[Move(0); 128]; 128],
                                pv_length: [0; 128],
                                killers: [[None; 2]; 128],
                                eval_stack: [0; 128],
                                start_time: search_start,
                                time_limit: Duration::from_millis(movetime),
                                is_movetime: is_movetime || fixed_limit,
                                max_depth,
                                node_limit,
                            };
                            search_root(&b_c, &mut state, thread_id)
                        });
                        handles.push(handle);
                    }

                    let deadline = Instant::now() + Duration::from_millis(movetime.saturating_sub(50));
                    while !self.stop_flag.load(Ordering::Relaxed)
                        && (fixed_limit || Instant::now() < deadline)
                    {
                        thread::sleep(Duration::from_millis(5));
                    }
                    self.stop_flag.store(true, Ordering::Relaxed);

                    // Prefer the primary worker's completed-iteration move.
                    // The other Lazy SMP workers assist through the shared TT;
                    // their join order must not overwrite the primary result.
                    let mut primary_move = None;
                    let mut fallback_move = None;
                    for (thread_id, h) in handles.into_iter().enumerate() {
                        if let Ok(Some(m)) = h.join() {
                            if thread_id == 0 {
                                primary_move = Some(m);
                            } else if fallback_move.is_none() {
                                fallback_move = Some(m);
                            }
                        }
                    }

                    // Every worker flushes its local node batch before returning,
                    // so this is the final aggregate count after all joins.
                    let total_nodes = self.global_nodes.load(Ordering::Relaxed);
                    let elapsed = search_start.elapsed().as_millis();
                    let nps = if elapsed > 0 {
                        (total_nodes as u128 * 1000 / elapsed) as u64
                    } else {
                        0
                    };
                    println!("info nodes {} time {} nps {}", total_nodes, elapsed, nps);

                    let best_m = primary_move.or(fallback_move);
                    let final_move = best_m.or_else(|| {
                        let mut moves = ScoredMoveList::new();
                        self.board.generate_pseudo_legal(&self.tables, &mut moves);
                        for i in 0..moves.count {
                            let m = moves.moves[i];
                            if self.board.make_move(m, &self.tables, &self.zobrist).is_some() {
                                return Some(m);
                            }
                        }
                        None
                    });

                    println!("bestmove {}", final_move.map(|m| m.to_uci()).unwrap_or_else(|| "0000".to_string()));
                }
                "perft" => {
                    let depth = tokens.get(1).and_then(|v| v.parse::<u32>().ok()).unwrap_or(1);
                    let start = Instant::now();
                    let nodes = perft(&self.board, depth, &self.tables, &self.zobrist);
                    println!("info string perft depth {} nodes {} time {}", depth, nodes, start.elapsed().as_millis());
                }
                "stop" => {
                    self.stop_flag.store(true, Ordering::Relaxed);
                }
                "quit" => {
                    break;
                }
                _ => {}
            }
        }
    }
}

fn main() {
    let mut engine = UciEngine::new();
    engine.run();
}
#[cfg(test)]
mod engine_invariant_tests {
    use super::*;

    fn apply_uci(board: &Board, uci: &str, tables: &AttackTables, zobrist: &Zobrist) -> Board {
        let mut moves = ScoredMoveList::new();
        board.generate_pseudo_legal(tables, &mut moves);
        for i in 0..moves.count {
            let m = moves.moves[i];
            if m.to_uci() == uci {
                return board.make_move(m, tables, zobrist)
                    .unwrap_or_else(|| panic!("move {} was generated but rejected as illegal", uci));
            }
        }
        panic!("move {} was not generated", uci);
    }

    fn assert_accumulators_match_refresh(board: &Board) {
        let mut rebuilt = board.clone();
        rebuilt.refresh_accumulator(Color::White);
        rebuilt.refresh_accumulator(Color::Black);
        assert_eq!(board.white_accumulator.vals, rebuilt.white_accumulator.vals);
        assert_eq!(board.black_accumulator.vals, rebuilt.black_accumulator.vals);
    }

    #[test]
    fn start_position_perft_through_depth_five() {
        let zobrist = Zobrist::new();
        let tables = AttackTables::new();
        let board = Board::from_fen(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            &zobrist,
        ).unwrap();
        let expected = [20, 400, 8_902, 197_281, 4_865_609];
        for (i, &nodes) in expected.iter().enumerate() {
            assert_eq!(perft(&board, (i + 1) as u32, &tables, &zobrist), nodes, "perft depth {}", i + 1);
        }
    }

    #[test]
    fn accumulator_sync_survives_castling_en_passant_promotion_and_king_mirror() {
        let zobrist = Zobrist::new();
        let tables = AttackTables::new();

        let castle_kingside = Board::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", &zobrist).unwrap();
        let castle_kingside = apply_uci(&castle_kingside, "e1g1", &tables, &zobrist);
        assert_accumulators_match_refresh(&castle_kingside);

        let castle_queenside = Board::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", &zobrist).unwrap();
        let castle_queenside = apply_uci(&castle_queenside, "e1c1", &tables, &zobrist);
        assert_accumulators_match_refresh(&castle_queenside);

        let black_castle = Board::from_fen("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", &zobrist).unwrap();
        let black_castle = apply_uci(&black_castle, "e8g8", &tables, &zobrist);
        assert_accumulators_match_refresh(&black_castle);

        let ep = Board::from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", &zobrist).unwrap();
        let ep = apply_uci(&ep, "e5d6", &tables, &zobrist);
        assert_accumulators_match_refresh(&ep);

        let promotion = Board::from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", &zobrist).unwrap();
        let promotion = apply_uci(&promotion, "a7a8q", &tables, &zobrist);
        assert_accumulators_match_refresh(&promotion);

        let mirror = Board::from_fen("4k3/8/8/8/8/8/8/3K4 w - - 0 1", &zobrist).unwrap();
        let mirror = apply_uci(&mirror, "d1e1", &tables, &zobrist);
        assert_accumulators_match_refresh(&mirror);

        let black_mirror = Board::from_fen("3k4/8/8/8/8/8/8/4K3 b - - 0 1", &zobrist).unwrap();
        let black_mirror = apply_uci(&black_mirror, "d8e8", &tables, &zobrist);
        assert_accumulators_match_refresh(&black_mirror);
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod nnue_simd_tests {
    use super::*;

    #[test]
    fn avx2_output_dot_product_matches_scalar_i32() {
        if !std::is_x86_feature_detected!("avx2") { return; }
        let zobrist = Zobrist::new();
        let board = Board::from_fen(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            &zobrist,
        ).unwrap();
        let bucket = ((board.all_occ.count_ones() as usize).saturating_sub(2) / 4).min(7);
        let (us, them) = (&board.white_accumulator, &board.black_accumulator);
        let mut scalar = 0i32;
        for i in 0..1024 {
            let u = us.vals[i].clamp(0, 255) as i32;
            let t = them.vals[i].clamp(0, 255) as i32;
            scalar += u * u * NETWORK.output_weights[bucket][i] as i32;
            scalar += t * t * NETWORK.output_weights[bucket][1024 + i] as i32;
        }
        let simd = unsafe { evaluate_nnue_avx2(us, them, bucket) };
        assert_eq!(simd, scalar);
    }
}
