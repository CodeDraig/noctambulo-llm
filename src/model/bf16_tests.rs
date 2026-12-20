//! Compare a complete training step and cached inference on identical weights.
use super::{KvCacheDtype, Llm, ModelConfig};
use crate::{config::DType, train};
use burn::module::{Module, ModuleVisitor, Param};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::{Device, Int, Tensor, TensorData};

fn tokens(device: &Device, batch: usize, start: usize, length: usize) -> Tensor<2, Int> {
    let ids = (start..start + batch * length)
        .map(|i| ((37 * i + 11) % 157) as i32)
        .collect();
    Tensor::from_data(TensorData::new(ids, [batch, length]), device)
}

fn values<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    let data = t.into_data().try_to_vec::<f32>().unwrap();
    assert!(data.iter().all(|v| v.is_finite()));
    data
}

fn parameters(model: &Llm, grads: Option<&GradientsParams>) -> Vec<f32> {
    struct Collect<'a>(Option<&'a GradientsParams>, Vec<f32>);
    impl ModuleVisitor for Collect<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            let tensor = match self.0 {
                Some(g) => g.get::<D>(param.id).expect("missing parameter gradient"),
                None => param.val(),
            };
            self.1.extend(values(tensor));
        }
    }
    let mut collect = Collect(grads, vec![]);
    model.visit(&mut collect);
    collect.1
}

struct Step {
    logits: Vec<f32>,
    loss: f32,
    gradients: Vec<f32>,
    update: Vec<f32>,
    decoded: Vec<f32>,
}

fn step(initial: &Llm, device: Device) -> Step {
    let train_device = device.clone().autodiff();
    let model = initial
        .clone()
        .to_device(&device)
        .train()
        .with_compute_dtype(DType::BF16, &train_device)
        .unwrap();
    let before = parameters(initial, None);
    assert_eq!(before, parameters(&model, None));
    let output = model.forward(tokens(&train_device, 2, 0, 16));
    let logits = values(output.clone());
    // The tied projection returns the BF16 product widened to f32 for loss.
    assert!(logits.iter().all(|x| x.to_bits() & 0xffff == 0));
    let targets = tokens(&train_device, 2, 1, 16).reshape([32, 1]);
    let loss = train::compute_loss(output.reshape([32, 157]), targets, Default::default());
    let loss_value = values(loss.clone())[0];
    let grads = GradientsParams::from_grads(loss.backward(), &model);
    let gradients = parameters(&model, Some(&grads));
    assert_eq!(gradients.len(), before.len());
    assert!(gradients.iter().any(|g| g.abs() > 1e-4));
    let mut adam = AdamWConfig::new()
        .with_weight_decay(0.0)
        .init()
        .with_grad_clipping(burn::grad_clipping::GradientClipping::NormSingleAxis(1.0));
    let trained = adam.step(3e-4, model, grads).valid();
    let update: Vec<_> = parameters(&trained, None)
        .into_iter()
        .zip(before)
        .map(|(a, b)| a - b)
        .collect();
    assert!(update.iter().any(|x| x.abs() > 1e-4));
    let mut cache = trained.new_kv_caches(16, KvCacheDtype::F32, &device);
    let mut decoded = values(trained.forward_with_cache(tokens(&device, 1, 0, 8), 0, &mut cache));
    for pos in 8..16 {
        decoded.extend(values(trained.forward_with_cache(
            tokens(&device, 1, pos, 1),
            pos,
            &mut cache,
        )));
    }
    assert!(decoded.iter().all(|x| x.to_bits() & 0xffff == 0));
    Step {
        logits,
        loss: loss_value,
        gradients,
        update,
        decoded,
    }
}

fn fixture() -> Llm {
    let cpu = Device::flex();
    cpu.seed(47);
    ModelConfig::new(157, 64, 4, Some(2), 2, 16, 0.0, 0.0)
        .init_model(&cpu.autodiff())
        .valid()
}

#[test]
fn bf16_flex_trains_and_decodes() {
    let cpu = Device::flex();
    let model = fixture();
    let full = values(model.forward(tokens(&cpu, 2, 0, 16)));
    let result = step(&model, cpu);
    assert_ne!(full, result.logits);
    assert!(result.loss > 0.0);
    assert_eq!(result.decoded.len(), 16 * 157);
    assert_eq!(result.gradients.len(), result.update.len());
}

fn check_dropout(device: Device) {
    let ad = device.clone().autodiff();
    let model = ModelConfig::new(157, 64, 4, Some(2), 2, 16, 0.2, 0.0)
        .init_model(&ad)
        .train()
        .with_compute_dtype(DType::BF16, &ad)
        .unwrap();
    for block in &model.blocks {
        for layer in [
            &block.attn.attn_dropout,
            &block.attn.resid_dropout,
            &block.mlp.mlp_dropout,
        ] {
            let mask = values(layer.forward(Tensor::<2>::ones([128, 256], &ad)));
            let dropped = mask.iter().filter(|&&x| x == 0.0).count();
            let rate = dropped as f64 / mask.len() as f64;
            assert!((rate - 0.2).abs() < 0.03, "dropout rate {rate}");
            assert!(mask.iter().all(|&x| x == 0.0 || x == 1.25));
        }
    }
    let forward = || values(model.forward(tokens(&ad, 2, 0, 16)));
    assert_ne!(forward(), forward());

    // The trainer validates on the autodiff device. Disabling dropout
    // must depend on the module's mode even when gradients are possible.
    let valid = model.valid();
    let inference = values(valid.forward(tokens(&device, 2, 0, 16)));
    for _ in 0..2 {
        assert_eq!(inference, values(valid.forward(tokens(&ad, 2, 0, 16))));
    }
}

#[test]
fn bf16_flex_dropout_modes() {
    check_dropout(Device::flex());
}

#[cfg(any(feature = "vulkan", feature = "rocm", feature = "cuda"))]
fn compare(device: Device) {
    fn close(label: &str, reference: &[f32], actual: &[f32], limit: f64) {
        assert_eq!(reference.len(), actual.len());
        let norm = reference.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
        let error = reference
            .iter()
            .zip(actual)
            .map(|(&x, &y)| f64::from(x - y).powi(2))
            .sum::<f64>();
        let relative = (error / norm).sqrt();
        eprintln!("{label} relative L2 error {relative:.6e}");
        assert!(relative < limit, "{label} relative L2 error {relative}");
    }
    eprintln!("{device:?} {:?}", device.identity());
    let initial = fixture();
    let reference = step(&initial, Device::flex());
    let actual = step(&initial, device);
    assert!((reference.loss - actual.loss).abs() < 0.001);
    close("logits", &reference.logits, &actual.logits, 0.01);
    close("gradients", &reference.gradients, &actual.gradients, 0.02);
    close("AdamW update", &reference.update, &actual.update, 0.05);
    close("cached logits", &reference.decoded, &actual.decoded, 0.02);
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a discrete Vulkan GPU with BF16 matrix support"]
fn bf16_vulkan_matches_flex() {
    compare(Device::vulkan(burn::tensor::DeviceKind::DiscreteGpu(0)));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA GPU with BF16 matrix support"]
fn bf16_cuda_matches_flex() {
    compare(Device::cuda(0));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA GPU with BF16 matrix support"]
fn bf16_cuda_dropout_modes() {
    check_dropout(Device::cuda(0));
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires an Intel Arc B580 with Vulkan BF16 matrix support"]
fn bf16_arc_clips_large_matrix_gradients_to_unit_norm() {
    check_large_matrix_clipping(Device::vulkan(burn::tensor::DeviceKind::DiscreteGpu(0)));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA GPU"]
fn bf16_cuda_clips_large_matrix_gradients_to_unit_norm() {
    check_large_matrix_clipping(Device::cuda(0));
}

#[cfg(any(feature = "vulkan", feature = "cuda"))]
fn check_large_matrix_clipping(device: Device) {
    // A 350M feed-forward matrix. BF16 training keeps gradients in f32.
    let mut rng = crate::generate::XorshiftRng::new(4321);
    let data = (0..1408 * 3840)
        .map(|_| (rng.next_f32() - 0.5) * 0.006)
        .collect::<Vec<_>>();
    let clipped_norm = |device: Device| {
        let g = Tensor::<2>::from_data(TensorData::new(data.clone(), [1408, 3840]), &device);
        let clip = burn::grad_clipping::GradientClipping::NormSingleAxis(1.0);
        values(clip.clip_gradient(g))
            .iter()
            .map(|x| f64::from(*x).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let reference = clipped_norm(Device::flex());
    let actual = clipped_norm(device.clone());
    assert!((reference - 1.0).abs() < 1e-5, "Flex {reference}");
    assert!(
        (actual - 1.0).abs() < 1e-5,
        "{device:?} {actual}, Flex {reference}"
    );
    assert_eq!(actual, clipped_norm(device));
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires an Intel Arc B580 with Vulkan BF16 matrix support"]
fn bf16_arc_up_projection_matches_flex_at_midpoint() {
    fn project(device: Device) -> f32 {
        let mut mlp = super::SwiGluMlpConfig {
            n_embd: 128,
            hidden: 512,
            dropout: 0.2,
        }
        .init(&device);
        // The tiny second term is half an f32 ULP of the first product.
        // Losing it there leaves an exact BF16 midpoint after the third term.
        let mut weights = vec![0.0f32; 128 * 512];
        weights[0] = -0.5;
        weights[512] = 2.0f32.powi(-25);
        weights[6 * 512] = 41.0 / 1024.0;
        mlp.up_proj.weight = Param::initialized(
            burn::module::ParamId::new(),
            Tensor::from_data(TensorData::new(weights, [128, 512]), &device),
        );
        let mut input = vec![1.0f32; 16 * 128];
        input[128] += 1.0 / 128.0;
        let x = Tensor::from_data(TensorData::new(input, [1, 16, 128]), &device);
        let short = x.clone().slice([0..1, 0..2, 0..128]);
        let native =
            super::layers::bf16_matmul(short.clone().reshape([2, 128]), mlp.up_proj.weight.val());
        assert_eq!(values(mlp.project_up(short, true)), values(native));
        values(mlp.project_up(x, true))[512]
    }

    let expected = project(Device::flex());
    assert_eq!(expected, -0.46484375);
    let arc = Device::vulkan(burn::tensor::DeviceKind::DiscreteGpu(0));
    assert_eq!(project(arc), expected);
}

#[cfg(feature = "rocm")]
#[test]
#[ignore = "requires a ROCm GPU"]
fn bf16_rocm_matches_flex() {
    compare(Device::rocm(0));
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a discrete Vulkan GPU with BF16 matrix support"]
fn bf16_vulkan_dropout_modes() {
    check_dropout(Device::vulkan(burn::tensor::DeviceKind::DiscreteGpu(0)));
}

#[cfg(feature = "rocm")]
#[test]
#[ignore = "requires a ROCm GPU"]
fn bf16_rocm_dropout_modes() {
    check_dropout(Device::rocm(0));
}
