use crate::errors::ComplixError;
use crate::types::{Chunk, ChunkConfig, ChunkKind};
use regex::Regex;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

#[derive(Debug)]
struct ParsedAttributes {
    id: String,
    kind: ChunkKind,
    target: Option<PathBuf>,
    model: Option<String>,
    temperature: Option<f32>,
}

pub fn scan_spec_files(dir: &Path) -> Result<Vec<PathBuf>, ComplixError> {
    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in WalkDir::new(dir).sort_by_file_name() {
        let entry = entry.map_err(|e| ComplixError::IoError(e.into()))?;
        let p = entry.path();
        if p.is_file() {
            if let Some(ext) = p.extension() {
                if ext == "cplx" {
                    paths.push(p.to_path_buf());
                }
            }
        }
    }
    paths.sort();
    Ok(paths)
}

fn tokenize_info_string(info: &str) -> Vec<String> {
    let mut tokens: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;

    for ch in info.chars() {
        match ch {
            '"' => {
                in_quotes = !in_quotes;
                current.push('"');
            }
            ' ' | '\t' if !in_quotes => {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
            }
            c => {
                current.push(c);
            }
        }
    }

    if !current.is_empty() {
        tokens.push(current);
    }

    tokens
}

fn parse_info_string(info: &str, file: &Path) -> Result<ParsedAttributes, ComplixError> {
    let make_err = |message: String| ComplixError::ParseError {
        file: file.to_path_buf(),
        message,
    };

    let tokens = tokenize_info_string(info);
    let mut iter = tokens.into_iter();

    // skip leading "cplx" token if present
    if let Some(first) = iter.next() {
        if first != "cplx" {
            // It's acceptable if there's no leading "cplx", but the spec says skip leading "cplx" token.
            // If the first token isn't "cplx", put it back into processing.
            iter = std::iter::once(first).chain(iter);
        }
    }

    let mut attrs: HashMap<String, String> = HashMap::new();

    for token in iter {
        if token.trim().is_empty() {
            continue;
        }
        if let Some(eq_pos) = token.find('=') {
            let key = token[..eq_pos].to_string();
            let mut value = token[eq_pos + 1..].to_string();
            if value.starts_with('"') && value.ends_with('"') && value.len() >= 2 {
                value = value[1..value.len() - 1].to_string();
            }
            attrs.insert(key, value);
        } else {
            return Err(make_err(format!(
                "Invalid token in cplx info string: '{}'",
                token
            )));
        }
    }

    let id = if let Some(v) = attrs.remove("id") {
        v
    } else {
        return Err(ComplixError::MissingAttribute {
            file: file.to_path_buf(),
            chunk_id: "<unknown>".to_string(),
            attribute: "id".to_string(),
        });
    };

    let kind_str = if let Some(v) = attrs.remove("kind") {
        v
    } else {
        return Err(ComplixError::MissingAttribute {
            file: file.to_path_buf(),
            chunk_id: id.clone(),
            attribute: "kind".to_string(),
        });
    };

    let kind = match kind_str.as_str() {
        "literal" => ChunkKind::Literal,
        "prompt" => ChunkKind::Prompt,
        other => {
            return Err(make_err(format!(
                "Unknown chunk kind '{}' for chunk '{}'",
                other, id
            )))
        }
    };

    let target = attrs.remove("target").map(PathBuf::from);
    let model = attrs.remove("model");

    let temperature = if let Some(temp_s) = attrs.remove("temp") {
        match temp_s.parse::<f32>() {
            Ok(v) => Some(v),
            Err(_) => {
                return Err(make_err(format!(
                    "Invalid temperature '{}' for chunk '{}'",
                    temp_s, id
                )))
            }
        }
    } else {
        None
    };

    Ok(ParsedAttributes {
        id,
        kind,
        target,
        model,
        temperature,
    })
}

pub fn parse_cplx_file(path: &Path) -> Result<Vec<Chunk>, ComplixError> {
    use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd};

    let source = std::fs::read_to_string(path).map_err(|e| ComplixError::IoError(e))?;
    let parser = Parser::new_ext(&source, Options::all());

    let dep_re =
        Regex::new(r"\{\{chunk:([a-zA-Z0-9_.:-]+)\}\}").expect("dependency regex should compile");

    let mut in_cplx_block = false;
    let mut current_attrs: Option<ParsedAttributes> = None;
    let mut content_buf = String::new();
    let mut chunks: Vec<Chunk> = Vec::new();

    for event in parser {
        match event {
            Event::Start(Tag::CodeBlock(CodeBlockKind::Fenced(info))) => {
                let info_trimmed = info.trim();
                if info_trimmed.starts_with("cplx") {
                    // Parse info-string, if error return immediately
                    let attrs = parse_info_string(info_trimmed, path)?;
                    in_cplx_block = true;
                    current_attrs = Some(attrs);
                    content_buf.clear();
                }
            }
            Event::Text(text) => {
                if in_cplx_block {
                    content_buf.push_str(&text);
                }
            }
            Event::End(TagEnd::CodeBlock) => {
                if in_cplx_block {
                    if let Some(attrs) = current_attrs.take() {
                        // extract dependencies
                        let deps: Vec<String> = dep_re
                            .captures_iter(&content_buf)
                            .filter_map(|cap| cap.get(1).map(|m| m.as_str().to_string()))
                            .collect();

                        let config = ChunkConfig {
                            model: attrs.model,
                            temperature: attrs.temperature,
                        };

                        let chunk = Chunk {
                            id: attrs.id,
                            kind: attrs.kind,
                            target: attrs.target,
                            raw_template: content_buf.clone(),
                            config,
                            dependencies: deps,
                        };

                        chunks.push(chunk);
                    }
                    in_cplx_block = false;
                    content_buf.clear();
                }
            }
            _ => {}
        }
    }

    Ok(chunks)
}

pub fn parse_all_specs(dir: &Path) -> Result<Vec<Chunk>, ComplixError> {
    let files = scan_spec_files(dir)?;
    let mut all_chunks: Vec<Chunk> = Vec::new();
    let mut id_map: HashMap<String, String> = HashMap::new();

    for file in files {
        let chunks = parse_cplx_file(&file)?;
        for chunk in chunks {
            let id = chunk.id.clone();
            let file_display = file.display().to_string();
            if let Some(prev) = id_map.get(&id) {
                return Err(ComplixError::DuplicateChunkId {
                    id,
                    file1: prev.clone(),
                    file2: file_display,
                });
            }
            id_map.insert(id.clone(), file_display);
            all_chunks.push(chunk);
        }
    }

    Ok(all_chunks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Write;
}