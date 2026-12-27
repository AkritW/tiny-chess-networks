use std::fmt::Write as _;
use std::sync::{Arc, LazyLock};

use cozy_chess::{
    BitBoard, Board, BoardBuilder, BoardBuilderError, CastleRights, Color, File, Move, Piece, Rank,
    Square, get_between_rays, get_bishop_moves, get_bishop_rays, get_king_moves, get_knight_moves,
    get_pawn_attacks, get_pawn_quiets, get_rook_moves, get_rook_rays,
};
use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyIndexError, PyKeyError, PyValueError};
use pyo3::prelude::*;

const POLICY_SIZE: usize = 1858;
const UNDERPROMOTIONS: [u8; 3] = [2, 3, 4]; // N, B, R

const CHECKMATE: u8 = 0;
const STALEMATE: u8 = 1;
const INSUFFICIENT_MATERIAL: u8 = 2;
const FIFTY_MOVES: u8 = 3;
const REPETITION: u8 = 4;

type MoveEntry = (u8, u8, u8); // (from, to, underpromotion or 0)

static MOVE_LIST: LazyLock<Vec<MoveEntry>> = LazyLock::new(|| {
    let mut entries = Vec::with_capacity(POLICY_SIZE);
    for from in 0..64i32 {
        for to in 0..64i32 {
            let file_step = to % 8 - from % 8;
            let rank_step = to / 8 - from / 8;
            let queen = (file_step, rank_step) != (0, 0)
                && (file_step == 0 || rank_step == 0 || file_step.abs() == rank_step.abs());
            let (a, b) = (file_step.abs(), rank_step.abs());
            let knight = (a == 1 && b == 2) || (a == 2 && b == 1);
            if !(queen || knight) {
                continue;
            }
            entries.push((from as u8, to as u8, 0));
            if from / 8 == 6 && rank_step == 1 && file_step.abs() <= 1 {
                for piece in UNDERPROMOTIONS {
                    entries.push((from as u8, to as u8, piece));
                }
            }
        }
    }
    assert_eq!(entries.len(), POLICY_SIZE);
    entries
});

const KEYS: usize = 7 << 12;

// [turn][move_key] -> policy index (-1 if invalid); Black's ranks flipped, queen promo shares plain index.
static INDEX_TABLE: LazyLock<Vec<[i16; KEYS]>> = LazyLock::new(|| {
    let mut table = vec![[-1i16; KEYS]; 2];
    for (index, &(from, to, promotion)) in MOVE_LIST.iter().enumerate() {
        let promotions: &[u8] = if promotion != 0 { &[promotion] } else { &[0, 5] };
        for &piece in promotions {
            table[1][key(from, to, piece) as usize] = index as i16;
            table[0][key(from ^ 56, to ^ 56, piece) as usize] = index as i16;
        }
    }
    table
});

const fn key(from: u8, to: u8, promotion: u8) -> u16 {
    (promotion as u16) << 12 | (from as u16) << 6 | to as u16
}

fn move_key(board: &Board, m: Move) -> u16 {
    let us = board.side_to_move();
    // cozy-chess encodes castling as king-to-rook; convert to standard king-2-squares.
    let to = if board.colors(us).has(m.to) {
        let file = if m.to.file() > m.from.file() { File::G } else { File::C };
        Square::new(file, m.from.rank())
    } else {
        m.to
    };
    let promotion = m.promotion.map_or(0, |p| p as u8 + 1);
    key(m.from as u8, to as u8, promotion)
}

fn is_zeroing_move(board: &Board, m: Move) -> bool {
    board.pieces(Piece::Pawn).has(m.from) || board.colors(!board.side_to_move()).has(m.to)
}

fn pseudo_legal_ep_square(board: &Board) -> Option<Square> {
    let ep_file = board.en_passant()?;
    let us = board.side_to_move();
    let ep_sq = Square::new(ep_file, Rank::Sixth.relative_to(us));
    let attackers = get_pawn_attacks(ep_sq, !us) & board.colored_pieces(us, Piece::Pawn);
    (!attackers.is_empty()).then_some(ep_sq)
}

fn legal_ep_square(board: &Board) -> Option<Square> {
    let ep_sq = pseudo_legal_ep_square(board)?;
    let us = board.side_to_move();
    let attackers = get_pawn_attacks(ep_sq, !us) & board.colored_pieces(us, Piece::Pawn);
    for from in attackers {
        if board.is_legal(Move { from, to: ep_sq, promotion: None }) {
            return Some(ep_sq);
        }
    }
    None
}

fn has_insufficient_material(board: &Board, color: Color) -> bool {
    let own = board.colors(color);
    let pawns = board.pieces(Piece::Pawn);
    let rooks_and_queens = board.pieces(Piece::Rook) | board.pieces(Piece::Queen);
    if !(own & (pawns | rooks_and_queens)).is_empty() {
        return false;
    }

    let knights = board.pieces(Piece::Knight);
    if !(own & knights).is_empty() {
        let theirs = board.colors(!color);
        return own.len() <= 2
            && (theirs & !board.pieces(Piece::King) & !board.pieces(Piece::Queen)).is_empty();
    }

    let bishops = board.pieces(Piece::Bishop);
    if !(own & bishops).is_empty() {
        let same_color = (bishops & BitBoard::DARK_SQUARES).is_empty()
            || (bishops & BitBoard::LIGHT_SQUARES).is_empty();
        return same_color && knights.is_empty() && pawns.is_empty();
    }

    true
}

fn is_insufficient_material(board: &Board) -> bool {
    has_insufficient_material(board, Color::White) && has_insufficient_material(board, Color::Black)
}

fn parse_fen(fen: &str) -> Result<(Board, u32, u32), String> {
    let mut parts = fen.split(' ').filter(|s| !s.is_empty());
    let board_str = parts.next().ok_or_else(|| format!("invalid FEN {fen:?}: empty"))?;

    let mut builder = BoardBuilder::empty();
    let mut rank_count = 0usize;
    for (rank_idx, row) in board_str.rsplit('/').enumerate() {
        let Some(rank) = Rank::try_index(rank_idx) else {
            return Err(format!("invalid FEN {fen:?}: too many ranks"));
        };
        rank_count += 1;
        let mut file_idx = 0usize;
        for ch in row.chars() {
            if let Some(skip) = ch.to_digit(10) {
                if skip == 0 || skip > 8 {
                    return Err(format!("invalid FEN {fen:?}: invalid digit {ch:?}"));
                }
                file_idx += skip as usize;
                if file_idx > File::NUM {
                    return Err(format!("invalid FEN {fen:?}: rank overflow"));
                }
            } else {
                let color = if ch.is_ascii_uppercase() { Color::White } else { Color::Black };
                let piece: Piece = ch
                    .to_ascii_lowercase()
                    .try_into()
                    .map_err(|_| format!("invalid FEN {fen:?}: invalid piece {ch:?}"))?;
                let Some(file) = File::try_index(file_idx) else {
                    return Err(format!("invalid FEN {fen:?}: rank overflow"));
                };
                *builder.square_mut(Square::new(file, rank)) = Some((piece, color));
                file_idx += 1;
            }
        }
        if file_idx != File::NUM {
            return Err(format!("invalid FEN {fen:?}: incomplete rank"));
        }
    }
    if rank_count != Rank::NUM {
        return Err(format!("invalid FEN {fen:?}: expected 8 ranks"));
    }

    builder.side_to_move = match parts.next() {
        Some("w") | None => Color::White,
        Some("b") => Color::Black,
        Some(t) => return Err(format!("invalid FEN {fen:?}: invalid side to move {t:?}")),
    };

    if let Some(castling_str) = parts.next()
        && castling_str != "-"
    {
        for ch in castling_str.chars() {
            let color = if ch.is_ascii_uppercase() { Color::White } else { Color::Black };
            let back = Rank::First.relative_to(color);
            let king_home = builder.square(Square::new(File::E, back)) == Some((Piece::King, color));
            match ch.to_ascii_lowercase() {
                'k' | 'h' => {
                    if king_home
                        && builder.square(Square::new(File::H, back)) == Some((Piece::Rook, color))
                    {
                        builder.castle_rights_mut(color).short = Some(File::H);
                    }
                }
                'q' | 'a' => {
                    if king_home
                        && builder.square(Square::new(File::A, back)) == Some((Piece::Rook, color))
                    {
                        builder.castle_rights_mut(color).long = Some(File::A);
                    }
                }
                'b'..='g' => {}
                _ => {
                    return Err(format!(
                        "invalid FEN {fen:?}: invalid castling char {ch:?}"
                    ));
                }
            }
        }
    }

    if let Some(ep_str) = parts.next()
        && ep_str != "-"
    {
        let sq: Square = ep_str
            .parse()
            .map_err(|_| format!("invalid FEN {fen:?}: invalid ep square {ep_str:?}"))?;
        builder.en_passant = Some(sq);
    }

    let halfmoves: u32 = match parts.next() {
        None => 0,
        Some(s) => s
            .parse()
            .map_err(|_| format!("invalid FEN {fen:?}: invalid halfmove clock {s:?}"))?,
    };
    let fullmoves: u32 = match parts.next() {
        None => 1,
        Some(s) => s
            .parse::<u32>()
            .map_err(|_| format!("invalid FEN {fen:?}: invalid fullmove number {s:?}"))?
            .max(1),
    };

    if parts.next().is_some() {
        return Err(format!("invalid FEN {fen:?}: too many fields"));
    }

    builder.halfmove_clock = halfmoves.min(100) as u8;
    builder.fullmove_number = fullmoves.clamp(1, u16::MAX as u32) as u16;

    let board = match builder.build() {
        Ok(b) => b,
        Err(BoardBuilderError::InvalidEnPassant) => {
            builder.en_passant = None;
            builder.build().map_err(|e| format!("invalid position {fen:?}: {e}"))?
        }
        Err(e) => return Err(format!("invalid position {fen:?}: {e}")),
    };
    Ok((board, halfmoves, fullmoves))
}

fn format_fen(board: &Board, halfmoves: u32, fullmoves: u32) -> String {
    let mut out = String::with_capacity(90);
    for &rank in Rank::ALL.iter().rev() {
        let mut empty = 0u8;
        for &file in &File::ALL {
            let sq = Square::new(file, rank);
            if let Some(piece) = board.piece_on(sq) {
                if empty > 0 {
                    out.push((b'0' + empty) as char);
                    empty = 0;
                }
                let mut ch: char = piece.into();
                if board.color_on(sq) == Some(Color::White) {
                    ch = ch.to_ascii_uppercase();
                }
                out.push(ch);
            } else {
                empty += 1;
            }
        }
        if empty > 0 {
            out.push((b'0' + empty) as char);
        }
        if rank > Rank::First {
            out.push('/');
        }
    }

    out.push(' ');
    out.push(if board.side_to_move() == Color::White { 'w' } else { 'b' });
    out.push(' ');

    let mut wrote_castling = false;
    for (color, short_ch, long_ch) in
        [(Color::White, 'K', 'Q'), (Color::Black, 'k', 'q')]
    {
        let rights = board.castle_rights(color);
        if rights.short.is_some() {
            out.push(short_ch);
            wrote_castling = true;
        }
        if rights.long.is_some() {
            out.push(long_ch);
            wrote_castling = true;
        }
    }
    if !wrote_castling {
        out.push('-');
    }

    if let Some(ep) = legal_ep_square(board) {
        let _ = write!(out, " {ep}");
    } else {
        out.push_str(" -");
    }
    let _ = write!(out, " {halfmoves} {fullmoves}");
    out
}

const RULE_ATTACKS: u16 = 1;
const RULE_PINS: u16 = 2;
const RULE_MOVES: u16 = 4;
const RULE_COUNTS: u16 = 8;
const RULE_MATERIAL: u16 = 16;
const RULE_ALL: u16 = 31;

fn rule_plane_count(features: u16) -> usize {
    let mut n = 0;
    for (bit, planes) in [(RULE_ATTACKS, 2), (RULE_PINS, 3), (RULE_MOVES, 2), (RULE_COUNTS, 2)] {
        if features & bit != 0 {
            n += planes;
        }
    }
    n
}

fn put(plane: &mut [f32], bits: BitBoard, white: bool) {
    let mut bits = if white { bits.0 } else { bits.0.swap_bytes() };
    while bits != 0 {
        plane[bits.trailing_zeros() as usize] = 1.0;
        bits &= bits - 1;
    }
}

fn piece_attacks(sq: Square, piece: Piece, color: Color, occupied: BitBoard) -> BitBoard {
    match piece {
        Piece::Pawn => get_pawn_attacks(sq, color),
        Piece::Knight => get_knight_moves(sq),
        Piece::Bishop => get_bishop_moves(sq, occupied),
        Piece::Rook => get_rook_moves(sq, occupied),
        Piece::Queen => get_bishop_moves(sq, occupied) | get_rook_moves(sq, occupied),
        Piece::King => get_king_moves(sq),
    }
}

fn pinned(board: &Board, color: Color) -> BitBoard {
    let king = board.king(color);
    let rooks_and_queens = board.pieces(Piece::Rook) | board.pieces(Piece::Queen);
    let bishops_and_queens = board.pieces(Piece::Bishop) | board.pieces(Piece::Queen);
    let snipers = ((get_rook_rays(king) & rooks_and_queens)
        | (get_bishop_rays(king) & bishops_and_queens))
        & board.colors(!color);
    let occupied = board.occupied();
    let own = board.colors(color);
    let mut pinned = BitBoard::EMPTY;
    for sniper in snipers {
        let between = get_between_rays(king, sniper) & occupied;
        if between.len() == 1 {
            pinned |= between & own;
        }
    }
    pinned
}

fn pseudo_legal_from(board: &Board, color: Color, sq: Square) -> BitBoard {
    let occupied = board.occupied();
    let own = board.colors(color);
    let piece = board.piece_on(sq).expect("an occupied square");
    if piece != Piece::Pawn {
        return piece_attacks(sq, piece, color, occupied) & !own;
    }
    (get_pawn_attacks(sq, color) & board.colors(!color)) | get_pawn_quiets(sq, color, occupied)
}

fn pseudo_legal_destinations(board: &Board, color: Color) -> BitBoard {
    let mut to = BitBoard::EMPTY;
    for sq in board.colors(color) {
        to |= pseudo_legal_from(board, color, sq);
    }
    to
}

#[derive(PartialEq, Eq)]
struct RepetitionKey {
    hash_no_ep: u64,
    pieces: [BitBoard; 6],
    colors: [BitBoard; 2],
    turn: Color,
    castling: [CastleRights; 2],
    ep: Option<Square>,
}

impl RepetitionKey {
    fn of(board: &Board) -> Self {
        RepetitionKey {
            hash_no_ep: board.hash_without_ep(),
            pieces: [
                board.pieces(Piece::Pawn),
                board.pieces(Piece::Knight),
                board.pieces(Piece::Bishop),
                board.pieces(Piece::Rook),
                board.pieces(Piece::Queen),
                board.pieces(Piece::King),
            ],
            colors: [board.colors(Color::White), board.colors(Color::Black)],
            turn: board.side_to_move(),
            castling: [*board.castle_rights(Color::White), *board.castle_rights(Color::Black)],
            ep: legal_ep_square(board),
        }
    }
}

struct Node {
    pos: Board,
    halfmoves: u32,
    fullmoves: u32,
    key: RepetitionKey,
    played: u16,
    parent: Option<Arc<Node>>,
}

#[pyclass(frozen, module = "tiny_chess_rust")]
struct RustPosition {
    node: Arc<Node>,
    legal: Vec<Move>,
    keys: Vec<u16>,
    indices: Vec<u16>,
    repeats: u32,
    ending: Option<u8>,
}

impl RustPosition {
    fn new(node: Arc<Node>) -> Self {
        let pos = &node.pos;
        let mut legal = Vec::with_capacity(64);
        pos.generate_moves(|moves| {
            legal.extend(moves);
            false
        });
        let keys: Vec<u16> = legal.iter().map(|&m| move_key(pos, m)).collect();
        let table = &INDEX_TABLE[usize::from(pos.side_to_move() == Color::White)];
        let indices = keys.iter().map(|&k| table[k as usize] as u16).collect();

        let mut repeats = 0;
        let mut earlier = node.parent.as_deref();
        while let Some(previous) = earlier {
            if previous.key == node.key {
                repeats += 1;
            }
            earlier = previous.parent.as_deref();
        }

        // Checkmate first: a mate on the 100th ply still wins.
        let ending = if legal.is_empty() {
            Some(if !pos.checkers().is_empty() { CHECKMATE } else { STALEMATE })
        } else if is_insufficient_material(pos) {
            Some(INSUFFICIENT_MATERIAL)
        } else if node.halfmoves >= 100 {
            Some(FIFTY_MOVES)
        } else if repeats >= 2 {
            Some(REPETITION)
        } else {
            None
        };
        RustPosition { node, legal, keys, indices, repeats, ending }
    }

    fn turn_index(&self) -> usize {
        usize::from(self.node.pos.side_to_move() == Color::White)
    }

    fn rule_features(&self, features: u16, planes: &mut [f32], scalars: &mut Vec<f32>) {
        let board = &self.node.pos;
        let us = board.side_to_move();
        let them = !us;
        let white = us == Color::White;
        let flip = |sq: usize| if white { sq } else { sq ^ 56 };
        let occupied = board.occupied();
        let mut chunks = planes.chunks_exact_mut(64);

        let mut attacked = [BitBoard::EMPTY; 2];
        let mut counts = [[0u8; 64]; 2];
        if features & (RULE_ATTACKS | RULE_COUNTS) != 0 {
            for (side, color) in [us, them].into_iter().enumerate() {
                for sq in board.colors(color) {
                    let piece = board.piece_on(sq).expect("an occupied square");
                    let hits = piece_attacks(sq, piece, color, occupied);
                    attacked[side] |= hits;
                    for to in hits {
                        counts[side][to as usize] += 1;
                    }
                }
            }
        }
        if features & RULE_ATTACKS != 0 {
            for bits in attacked {
                put(chunks.next().expect("a plane"), bits, white);
            }
        }
        if features & RULE_PINS != 0 {
            for bits in [pinned(board, us), pinned(board, them), board.checkers()] {
                put(chunks.next().expect("a plane"), bits, white);
            }
        }
        if features & RULE_MOVES != 0 {
            let mut ours = BitBoard::EMPTY;
            for &k in &self.keys {
                ours |= Square::index(usize::from(k & 63)).bitboard();
            }
            for bits in [ours, pseudo_legal_destinations(board, them)] {
                put(chunks.next().expect("a plane"), bits, white);
            }
        }
        if features & RULE_COUNTS != 0 {
            for side_counts in counts {
                let out = chunks.next().expect("a plane");
                for (sq, &n) in side_counts.iter().enumerate() {
                    out[flip(sq)] = (f32::from(n) / 4.0).min(1.0);
                }
            }
        }
        if features & RULE_MATERIAL != 0 {
            let starts = [8.0, 2.0, 2.0, 2.0, 1.0];
            let values = [1.0, 3.0, 3.0, 5.0, 9.0];
            let mut total = 0.0;
            for (i, piece) in [Piece::Pawn, Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen]
                .into_iter()
                .enumerate()
            {
                let ours = board.colored_pieces(us, piece).len() as f32;
                let theirs = board.colored_pieces(them, piece).len() as f32;
                scalars.push((ours - theirs) / starts[i]);
                total += (ours - theirs) * values[i];
            }
            scalars.push(total / 39.0);
        }
    }
}

#[pymethods]
impl RustPosition {
    #[new]
    #[pyo3(signature = (fen = None))]
    fn py_new(fen: Option<&str>) -> PyResult<Self> {
        let (pos, halfmoves, fullmoves) = match fen {
            None => (Board::default(), 0, 1),
            Some(fen) => parse_fen(fen).map_err(PyValueError::new_err)?,
        };
        let key = RepetitionKey::of(&pos);
        Ok(RustPosition::new(Arc::new(Node {
            pos,
            halfmoves,
            fullmoves,
            key,
            played: 0,
            parent: None,
        })))
    }

    fn play(&self, move_key: u16) -> PyResult<RustPosition> {
        let found = match self.ending {
            None => self.keys.iter().position(|&k| k == move_key),
            Some(_) => None,
        };
        let Some(i) = found else {
            return Err(PyValueError::new_err(format!("illegal move key {move_key}")));
        };
        let mv = self.legal[i];
        let zeroing = is_zeroing_move(&self.node.pos, mv);
        let halfmoves = if zeroing { 0 } else { self.node.halfmoves + 1 };
        let fullmoves = if self.node.pos.side_to_move() == Color::Black {
            self.node.fullmoves + 1
        } else {
            self.node.fullmoves
        };
        let mut pos = self.node.pos.clone();
        pos.play_unchecked(mv);
        let key = RepetitionKey::of(&pos);
        // Zeroing moves clear repetition history.
        let parent = (halfmoves > 0).then(|| self.node.clone());
        Ok(RustPosition::new(Arc::new(Node {
            pos,
            halfmoves,
            fullmoves,
            key,
            played: move_key,
            parent,
        })))
    }

    fn legal_keys(&self) -> Vec<u16> {
        if self.ending.is_some() { Vec::new() } else { self.keys.clone() }
    }

    fn legal_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        let mut mask = vec![false; POLICY_SIZE];
        if self.ending.is_none() {
            for &i in &self.indices {
                mask[i as usize] = true;
            }
        }
        PyArray1::from_vec(py, mask)
    }

    fn ending(&self) -> Option<u8> {
        self.ending
    }

    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (features = 0))]
    fn input_planes<'py>(
        &self,
        py: Python<'py>,
        features: u16,
    ) -> PyResult<(Bound<'py, numpy::PyArray3<f32>>, Bound<'py, PyArray1<f32>>)> {
        if features & !RULE_ALL != 0 {
            return Err(PyValueError::new_err(format!("unknown rule feature bits {features}")));
        }
        let board = &self.node.pos;
        let us = board.side_to_move();
        let them = !us;
        let white = us == Color::White;
        let count = 14 + rule_plane_count(features);

        let mut planes = vec![0f32; count * 64];
        let pieces =
            [Piece::Pawn, Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen, Piece::King];
        for (side, color) in [us, them].into_iter().enumerate() {
            for (r, &piece) in pieces.iter().enumerate() {
                let bits = board.colored_pieces(color, piece);
                put(&mut planes[(side * 6 + r) * 64..(side * 6 + r + 1) * 64], bits, white);
            }
        }
        // En passant marked on opponent's back rank (rank 8 after flip) in the pushed pawn's file.
        if let Some(ep) = pseudo_legal_ep_square(board) {
            planes[12 * 64 + 7 * 8 + ep.file() as usize] = 1.0;
        }
        planes[13 * 64..14 * 64].fill(1.0);

        let us_rights = board.castle_rights(us);
        let them_rights = board.castle_rights(them);
        let mut scalars = vec![
            f32::from(u8::from(us_rights.short.is_some())),
            f32::from(u8::from(us_rights.long.is_some())),
            f32::from(u8::from(them_rights.short.is_some())),
            f32::from(u8::from(them_rights.long.is_some())),
            f32::from(u8::from(self.repeats >= 1)),
            (f64::from(self.node.halfmoves) / 100.0) as f32,
        ];
        if features != 0 {
            self.rule_features(features, &mut planes[14 * 64..], &mut scalars);
        }
        let planes = PyArray1::from_vec(py, planes).reshape([count, 8, 8])?;
        Ok((planes, PyArray1::from_vec(py, scalars)))
    }

    fn repetition_marks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray3<f32>>> {
        let mut marks = vec![0f32; 2 * 64];
        if self.ending.is_none() && self.node.parent.is_some() {
            let flip = if self.node.pos.side_to_move() == Color::White { 0 } else { 56 };
            for (&m, &k) in self.legal.iter().zip(&self.keys) {
                if is_zeroing_move(&self.node.pos, m) {
                    continue;
                }
                let mut pos = self.node.pos.clone();
                pos.play_unchecked(m);
                let after = RepetitionKey::of(&pos);
                let mut seen = 0u32;
                let mut earlier = Some(&*self.node);
                while let Some(previous) = earlier {
                    if previous.key == after {
                        seen += 1;
                    }
                    earlier = previous.parent.as_deref();
                }
                if seen == 0 {
                    continue;
                }
                let mark = seen.min(2) as f32 / 2.0;
                let from = usize::from((k >> 6 & 63) as u8 ^ flip);
                let to = usize::from((k & 63) as u8 ^ flip);
                marks[from] = marks[from].max(mark);
                marks[64 + to] = marks[64 + to].max(mark);
            }
        }
        Ok(PyArray1::from_vec(py, marks).reshape([2, 8, 8])?)
    }

    fn move_to_index(&self, move_key: u32) -> PyResult<usize> {
        let index = if (move_key as usize) < KEYS {
            INDEX_TABLE[self.turn_index()][move_key as usize]
        } else {
            -1
        };
        if index < 0 {
            return Err(PyKeyError::new_err(move_key));
        }
        Ok(index as usize)
    }

    fn index_to_move(&self, index: usize) -> PyResult<u16> {
        let Some(&(mut from, mut to, mut promotion)) = MOVE_LIST.get(index) else {
            return Err(PyIndexError::new_err(index));
        };
        if self.node.pos.side_to_move() == Color::Black {
            from ^= 56;
            to ^= 56;
        }
        let rank = Square::index(usize::from(to)).rank();
        if promotion == 0
            && (rank == Rank::First || rank == Rank::Eighth)
            && self.node.pos.piece_on(Square::index(usize::from(from))) == Some(Piece::Pawn)
        {
            promotion = 5;
        }
        Ok(key(from, to, promotion))
    }

    #[getter]
    fn fen(&self) -> String {
        format_fen(&self.node.pos, self.node.halfmoves, self.node.fullmoves)
    }

    fn history(&self) -> (String, Vec<u16>) {
        let mut moves = Vec::new();
        let mut node = &self.node;
        while let Some(parent) = &node.parent {
            moves.push(node.played);
            node = parent;
        }
        moves.reverse();
        (format_fen(&node.pos, node.halfmoves, node.fullmoves), moves)
    }
}

#[pyfunction]
fn move_list() -> Vec<MoveEntry> {
    MOVE_LIST.clone()
}

#[pymodule]
fn tiny_chess_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustPosition>()?;
    m.add_function(wrap_pyfunction!(move_list, m)?)?;
    Ok(())
}
