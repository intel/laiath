pub enum ModelArch {
    Qwen35Moe,
    Qwen35Dense,
    Gemma4,
    Other,
}

impl ModelArch {
    pub fn from_arch_str(arch: &str) -> ModelArch {
        match arch {
            "qwen35moe" => ModelArch::Qwen35Moe,
            "qwen35" => ModelArch::Qwen35Dense,
            "gemma4" => ModelArch::Gemma4,
            _ => ModelArch::Other,
        }
    }
}
