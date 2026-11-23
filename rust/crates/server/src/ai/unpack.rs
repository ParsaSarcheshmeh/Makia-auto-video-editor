//! Unpacking a downloaded engine archive (zip, tar, tar.gz, tar.xz) into its folder, the way catalog._unpack did.
//!
//! Safety first: every member name, and for links the place they point to, must stay inside the target folder; one
//! that does not stops the whole unpack with "The archive contains an unsafe path" before anything is written.
//! Zip members are written as plain files without their stored permissions (as Python's zipfile did; the engine's
//! programs are made runnable afterwards). Tar members keep their permissions and symbolic links (the CUDA libraries
//! link to their versioned files).

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Component, Path, PathBuf};

const UNSAFE: &str = "The archive contains an unsafe path";

/// `target/name`, normalised without touching the disk; None when it leaves `target`.
fn inside(target: &Path, name: &Path) -> Option<PathBuf> {
    let mut out = target.to_path_buf();
    for c in name.components() {
        match c {
            Component::Normal(part) => out.push(part),
            Component::CurDir => {}
            Component::ParentDir => {
                if out == target || !out.pop() {
                    return None;
                }
            }
            Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    (out.starts_with(target)).then_some(out)
}

fn is_zip(path: &Path) -> bool {
    File::open(path).ok().and_then(|f| zip::ZipArchive::new(BufReader::new(f)).ok()).is_some()
}

/// A reader of the (possibly compressed) tar, chosen by the first bytes.
fn tar_reader(path: &Path) -> Result<Box<dyn Read>, String> {
    let mut head = [0u8; 6];
    let n = File::open(path).and_then(|mut f| f.read(&mut head)).map_err(|e| e.to_string())?;
    let file = BufReader::new(File::open(path).map_err(|e| e.to_string())?);
    Ok(if n >= 2 && head[..2] == [0x1f, 0x8b] {
        Box::new(flate2::read::GzDecoder::new(file))
    } else if n >= 6 && head == [0xfd, b'7', b'z', b'X', b'Z', 0] {
        Box::new(xz2::read::XzDecoder::new(file))
    } else {
        Box::new(file)
    })
}

fn check_tar(path: &Path, target: &Path) -> Result<(), String> {
    let mut archive = tar::Archive::new(tar_reader(path)?);
    for entry in archive.entries().map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.path().map_err(|e| e.to_string())?.into_owned();
        inside(target, &name).ok_or(UNSAFE)?;
        let kind = entry.header().entry_type();
        if let Some(link) = entry.link_name().map_err(|e| e.to_string())? {
            if kind.is_symlink() {
                inside(target, &name.parent().unwrap_or(Path::new("")).join(&link)).ok_or(UNSAFE)?;
            } else if kind.is_hard_link() {
                inside(target, &link).ok_or(UNSAFE)?;
            }
        }
    }
    Ok(())
}

/// Unpacks `archive` into `target` (an existing, resolved folder).
pub fn extract(archive: &Path, target: &Path) -> Result<(), String> {
    if is_zip(archive) {
        let mut zip = zip::ZipArchive::new(BufReader::new(File::open(archive).map_err(|e| e.to_string())?)).map_err(|e| e.to_string())?;
        let mut places = Vec::with_capacity(zip.len());
        for i in 0..zip.len() {
            let f = zip.by_index_raw(i).map_err(|e| e.to_string())?;
            let name = f.name().map_err(|e| e.to_string())?.into_owned();
            places.push((inside(target, Path::new(&name)).ok_or(UNSAFE)?, f.is_dir()));
        }
        for (i, (dest, dir)) in places.into_iter().enumerate() {
            if dir {
                std::fs::create_dir_all(&dest).map_err(|e| e.to_string())?;
                continue;
            }
            if let Some(parent) = dest.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let mut f = zip.by_index(i).map_err(|e| e.to_string())?;
            let mut out = File::create(&dest).map_err(|e| e.to_string())?;
            std::io::copy(&mut f, &mut out).map_err(|e| e.to_string())?;
        }
        return Ok(());
    }
    check_tar(archive, target)?;
    let mut tar = tar::Archive::new(tar_reader(archive)?);
    tar.set_preserve_permissions(true);
    tar.set_overwrite(true);
    tar.unpack(target).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_stay_inside() {
        let t = Path::new("/x/engines/llama");
        assert_eq!(inside(t, Path::new("a/b/../c")), Some(PathBuf::from("/x/engines/llama/a/c")));
        assert_eq!(inside(t, Path::new("../evil")), None);
        assert_eq!(inside(t, Path::new("/etc/passwd")), None);
        assert_eq!(inside(t, Path::new("a/../../b")), None);
        assert_eq!(inside(t, Path::new(".")), Some(PathBuf::from("/x/engines/llama")));
    }
}
