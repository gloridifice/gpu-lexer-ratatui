use crate::{Error, MAX_PARTS};

// Feature-v3 wire format from gpu-lexer/prepare-tree.js. Feeding UTF-8 bytes
// to its word hashes changes predictions even when the visible word is the same.
const WORD: u32 = 0;
const SPACE: u32 = 1;
const NEWLINE: u32 = 2;
const SYMBOL: u32 = 3;

fn kind(c: char) -> u32 {
    match c {
        '\n' | '\r' => NEWLINE,
        '\t' | '\x0b' | '\x0c' | ' ' => SPACE,
        '_' | 'a'..='z' | 'A'..='Z' | '0'..='9' => WORD,
        _ if !c.is_ascii() => WORD,
        _ => SYMBOL,
    }
}

fn normalized(c: char) -> u32 {
    if c.is_ascii() { c as u32 } else { b'_' as u32 }
}

#[derive(Default)]
pub(crate) struct Parts {
    pub features: Vec<[u32; 2]>,
    // End offsets in the original Rust string, not the model's UTF-16 offsets.
    pub ends: Vec<usize>,
}

pub(crate) fn prepare(source: &str) -> Result<Parts, Error> {
    let mut parts = Parts::default();
    let mut chars = source.char_indices().peekable();
    let mut at_line_start = true;
    let mut prev = None;
    while let Some((start, c)) = chars.next() {
        if parts.ends.len() == MAX_PARTS {
            return Err(Error::TooManyParts);
        }
        let k = kind(c);
        let first = normalized(c);
        let mut last;
        let mut flags = u32::from(at_line_start) << 4;
        let mut length = 0usize;
        let mut end = start;
        let mut hash = 2166136261u32;
        let mut hash2 = 0x9e3779b9u32;
        let mut current = c;
        loop {
            last = normalized(current);
            let units = current.len_utf16();
            end += current.len_utf8();
            length += units;
            match k {
                WORD => {
                    for _ in 0..units {
                        hash = (hash ^ last).wrapping_mul(16777619);
                        hash2 = (hash2 ^ last).wrapping_mul(2246822519);
                    }
                    flags |= match last as u8 {
                        b'a'..=b'z' => 1,
                        b'A'..=b'Z' => 2,
                        b'0'..=b'9' => 4,
                        _ => 8,
                    };
                }
                SPACE if current == '\t' => flags |= 32,
                SYMBOL if current == '\\' => flags |= 64,
                _ => (),
            }
            match chars.next_if(|&(_, next)| {
                (matches!(k, WORD | SPACE) && kind(next) == k) || (current == '\r' && next == '\n')
            }) {
                Some((_, next)) => current = next,
                None => break,
            }
        }
        let mut packed = k | length.ilog2().min(7) << 2 | first << 5 | last << 12;
        if k == WORD {
            packed |= (hash & 255) << 19;
            flags |= (hash2 & 127) << 15;
        }
        if let Some((previous, previous_kind)) = prev {
            let pair = [previous as u8, first as u8];
            let code = b"///**/--=>::</{{${}}->???.<>"
                .chunks_exact(2)
                .position(|p| p == pair)
                .map_or(0, |i| i as u32 + 1);
            let previous_flags = &mut parts.features.last_mut().unwrap()[1];
            *previous_flags |= code << 11;
            flags |= code << 7;
            if k == SYMBOL || previous_kind == SYMBOL {
                let generic = 1 + ((((previous + 1) * 131) ^ first) % 31);
                *previous_flags |= generic << 27;
                flags |= generic << 22;
            }
        }
        parts.features.push([packed, flags]);
        parts.ends.push(end);
        prev = Some((last, k));
        if k != SPACE {
            at_line_start = k == NEWLINE;
        }
    }
    Ok(parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_upstream_feature_wire_format_with_surrogates_and_pairs() {
        // Recorded from prepareTreeSource at the revision in model/README.md.
        let parts = prepare("$_𠮷\r\n\t->").unwrap();
        assert_eq!(
            parts.features,
            [
                [148611, 1476395024],
                [27655140, 47317000],
                [41382, 0],
                [37153, 4026531888],
                [185763, 3347077136],
                [255939, 100664704],
            ]
        );
        assert_eq!(parts.ends, [1, 6, 8, 9, 10, 11]);
    }

    #[test]
    fn oversized_input_is_rejected_before_gpu_allocation() {
        assert!(matches!(
            prepare(&";".repeat(MAX_PARTS + 1)),
            Err(Error::TooManyParts)
        ));
    }
}
