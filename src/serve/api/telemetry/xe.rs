//! Device-wide memory counters for Linux Intel Xe, which does not expose
//! the mem_info_vram_* sysfs files. See drm/xe_drm.h in the Linux UAPI.

use super::GpuMemory;
use std::{fs, os::fd::AsRawFd, path::Path};

#[repr(C)]
#[derive(Default)]
struct DeviceQuery {
    extensions: u64,
    query: u32,
    size: u32,
    data: u64,
    reserved: [u64; 2],
}

fn vram(regions: &[u8]) -> Option<(u64, u64)> {
    // drm_xe_query_mem_regions has an 8-byte header followed by
    // num_mem_regions records of type drm_xe_mem_region.
    const REGION_BYTES: usize = 88;
    const VRAM: u16 = 1;
    let count = u32::from_ne_bytes(regions.get(..4)?.try_into().ok()?) as usize;
    let data = regions.get(8..)?;
    if count.checked_mul(REGION_BYTES)? != data.len() {
        return None;
    }
    let mut used = 0u64;
    let mut total = 0u64;
    for region in data.chunks_exact(REGION_BYTES) {
        if u16::from_ne_bytes(region[..2].try_into().ok()?) == VRAM {
            total = total.checked_add(u64::from_ne_bytes(region[8..16].try_into().ok()?))?;
            used = used.checked_add(u64::from_ne_bytes(region[16..24].try_into().ok()?))?;
        }
    }
    (total > 0).then_some((used, total))
}

fn query_memory(node: &Path) -> Option<(u64, u64)> {
    let file = fs::File::open(node).ok()?;
    let request = libc::_IOWR::<DeviceQuery>(b'd' as u32, 0x40);
    let mut query = DeviceQuery {
        query: 1, // DRM_XE_DEVICE_QUERY_MEM_REGIONS
        ..Default::default()
    };
    // SAFETY: Both calls pass the live render fd and an initialized
    // drm_xe_device_query. The first requests only the required byte count.
    if unsafe { libc::ioctl(file.as_raw_fd(), request, &mut query) } != 0
        || !(8..=1024 * 1024).contains(&query.size)
    {
        return None;
    }
    let mut regions = vec![0u8; query.size as usize];
    query.data = regions.as_mut_ptr() as u64;
    // SAFETY: The writable buffer lives through the call and spans query.size bytes.
    if unsafe { libc::ioctl(file.as_raw_fd(), request, &mut query) } != 0 {
        return None;
    }
    vram(&regions)
}

pub(super) fn append_gpus(gpus: &mut Vec<GpuMemory>) {
    let Ok(entries) = fs::read_dir("/sys/class/drm") else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(node) = name.to_str().filter(|n| n.starts_with("renderD")) else {
            continue;
        };
        let Ok(driver) = fs::read_link(entry.path().join("device/driver")) else {
            continue;
        };
        if !driver.ends_with("xe") {
            continue;
        }
        if let Some((used_bytes, total_bytes)) = query_memory(&Path::new("/dev/dri").join(node)) {
            gpus.push(GpuMemory {
                index: gpus.len() as u32,
                name: format!("Intel Xe ({node})"),
                used_bytes,
                total_bytes,
                utilization_pct: None,
                source: "xe".into(),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_only_vram_and_rejects_incomplete_regions() {
        let mut data = vec![0; 8];
        data[..4].copy_from_slice(&3u32.to_ne_bytes());
        for (class, size, used) in [(0u16, 128u64, 32u64), (1, 8, 3), (1, 4, 1)] {
            let mut region = [0; 88];
            region[..2].copy_from_slice(&class.to_ne_bytes());
            region[8..16].copy_from_slice(&size.to_ne_bytes());
            region[16..24].copy_from_slice(&used.to_ne_bytes());
            data.extend(region);
        }
        assert_eq!(vram(&data), Some((4, 12)));
        assert_eq!(vram(&data[..data.len() - 1]), None);
        data[..4].copy_from_slice(&1u32.to_ne_bytes());
        assert_eq!(vram(&data[..96]), None);
        assert_eq!(vram(&[]), None);
    }
}
