//! Preserve the standard byte-level spans and offsets, then run BPE inside
//! each attested piece. The tokenizer file carries its own frozen cuts.
use super::{Lexicon, parse_form, pieces};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::tokenizer::normalizer::Range;
use tokenizers::{PreTokenizedString, PreTokenizer, Result};

pub(crate) const BOUNDARY_TYPE: &str = "NoctambuloBoundaryV1";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type")]
pub(crate) enum RuntimePreTokenizer {
    NoctambuloBoundaryV1 {
        #[serde(serialize_with = "write_cuts", deserialize_with = "read_cuts")]
        boundaries: Lexicon,
    },
    #[serde(untagged)]
    Standard(PreTokenizerWrapper),
}

// The spelling is recoverable from each analysis. Whole-form exceptions
// already influenced training and need no encoding rule.
fn write_cuts<S: Serializer>(lexicon: &Lexicon, out: S) -> std::result::Result<S::Ok, S::Error> {
    let mut forms: Vec<_> = lexicon
        .iter()
        .filter(|(_, cuts)| !cuts.is_empty())
        .map(|(word, _)| pieces(word, lexicon).0.join("|"))
        .collect();
    forms.sort_unstable();
    forms.serialize(out)
}

fn read_cuts<'de, D: Deserializer<'de>>(input: D) -> std::result::Result<Lexicon, D::Error> {
    let mut lexicon = Lexicon::new();
    for form in Vec::<String>::deserialize(input)? {
        let (word, cuts) = parse_form(&form)
            .ok_or_else(|| serde::de::Error::custom("invalid boundary spelling"))?;
        if cuts.is_empty() || lexicon.insert(word, cuts).is_some() {
            return Err(serde::de::Error::custom("missing or duplicate boundary"));
        }
    }
    Ok(lexicon)
}

impl PreTokenizer for RuntimePreTokenizer {
    fn pre_tokenize(&self, text: &mut PreTokenizedString) -> Result<()> {
        let boundaries = match self {
            Self::Standard(pre) => return pre.pre_tokenize(text),
            Self::NoctambuloBoundaryV1 { boundaries } => boundaries,
        };
        ByteLevel::default()
            .add_prefix_space(false)
            .pre_tokenize(text)?;
        text.split(|_, span| {
            let (parts, _) = pieces(span.get(), boundaries);
            if parts.len() == 1 {
                return Ok(vec![span]);
            }
            let mut slices = Vec::with_capacity(parts.len());
            let mut start = 0;
            for part in parts {
                let end = start + part.len();
                slices.push(
                    span.slice(Range::Normalized(start..end))
                        .ok_or("invalid byte-level boundary")?,
                );
                start = end;
            }
            Ok(slices)
        })
    }
}
