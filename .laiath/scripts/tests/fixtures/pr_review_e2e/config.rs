pub enum ModelArch {
    Qwen35Moe,
    Gemma4,
    Other,
}

impl ModelArch {
    pub fn from_arch_str(arch: &str) -> ModelArch {
        match arch {
            "qwen35moe" => ModelArch::Qwen35Moe,
            "gemma4" => ModelArch::Gemma4,
            _ => ModelArch::Other,
        }
    }
}
