//! Offline interventions only. No production config or model contract accepts these.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FusionAblation {
    #[default]
    Current,
    MagnitudeOnly,
    PhaseOnly,
    PhaseOnlyHf,
    PhaseOnlyHfTransition,
    Unfused,
    SafetyOnly,
}

impl FusionAblation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Current => "current",
            Self::MagnitudeOnly => "magnitude-only",
            Self::PhaseOnly => "phase-only",
            Self::PhaseOnlyHf => "phase-only-hf",
            Self::PhaseOnlyHfTransition => "phase-only-hf-transition",
            Self::Unfused => "unfused",
            Self::SafetyOnly => "safety-only",
        }
    }

    /// Diagnostic routing on the physical frequency grid. Fully synthesized
    /// bins keep the ordinary native result in the localized modes.
    #[cfg(any(feature = "ort-backend", test))]
    pub(crate) fn uses_model_magnitude(
        self,
        bin: usize,
        sample_rate: u32,
        fft_size: usize,
        weight: f32,
    ) -> bool {
        match self {
            Self::Current | Self::MagnitudeOnly => false,
            Self::PhaseOnlyHf | Self::PhaseOnlyHfTransition => {
                let high = bin * sample_rate as usize >= 8000 * fft_size;
                high && weight < 1.0 && (self == Self::PhaseOnlyHf || weight > 0.0)
            }
            Self::PhaseOnly | Self::Unfused | Self::SafetyOnly => true,
        }
    }

    #[cfg(any(feature = "ort-backend", test))]
    pub(crate) fn retains_phase_fusion(self) -> bool {
        matches!(
            self,
            Self::Current | Self::PhaseOnly | Self::PhaseOnlyHf | Self::PhaseOnlyHfTransition
        )
    }
}

impl std::str::FromStr for FusionAblation {
    type Err = &'static str;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "current" => Ok(Self::Current),
            "magnitude-only" => Ok(Self::MagnitudeOnly),
            "phase-only" => Ok(Self::PhaseOnly),
            "phase-only-hf" => Ok(Self::PhaseOnlyHf),
            "phase-only-hf-transition" => Ok(Self::PhaseOnlyHfTransition),
            "unfused" => Ok(Self::Unfused),
            "safety-only" => Ok(Self::SafetyOnly),
            _ => Err("unknown diagnostic fusion ablation"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ConditionAblation {
    #[default]
    Native,
    FixedCutoff,
    ActiveOne,
    FixedDetector,
}

impl ConditionAblation {
    pub fn apply(self, condition: &mut [f32]) {
        // Fixed predeclared interventions, not estimated from the reference or clip.
        // Inference sensitivity of frozen weights is NOT a no-condition training trial.
        if matches!(self, Self::FixedCutoff | Self::FixedDetector) {
            condition[1] = 0.5;
        }
        if matches!(self, Self::ActiveOne | Self::FixedDetector) {
            condition[2] = 1.0;
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::FixedCutoff => "fixed-cutoff",
            Self::ActiveOne => "active-one",
            Self::FixedDetector => "fixed-detector",
        }
    }
}

impl std::str::FromStr for ConditionAblation {
    type Err = &'static str;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "native" => Ok(Self::Native),
            "fixed-cutoff" => Ok(Self::FixedCutoff),
            "active-one" => Ok(Self::ActiveOne),
            "fixed-detector" => Ok(Self::FixedDetector),
            _ => Err("unknown diagnostic condition ablation"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conditions_preserve_rate_and_only_intervene_on_requested_inputs() {
        for (mode, expected) in [
            (ConditionAblation::Native, [0.91875, 0.8, 0.0]),
            (ConditionAblation::FixedCutoff, [0.91875, 0.5, 0.0]),
            (ConditionAblation::ActiveOne, [0.91875, 0.8, 1.0]),
            (ConditionAblation::FixedDetector, [0.91875, 0.5, 1.0]),
        ] {
            let mut condition = [0.91875, 0.8, 0.0];
            mode.apply(&mut condition);
            assert_eq!(condition, expected);
            assert_eq!(mode.as_str().parse(), Ok(mode));
        }
        assert!("typo".parse::<ConditionAblation>().is_err());
        assert!("typo".parse::<FusionAblation>().is_err());
    }
}

#[cfg(test)]
mod crossover_control_tests {
    use super::FusionAblation;

    #[test]
    fn localized_controls_only_route_the_registered_bins() {
        for (rate, boundary) in [(44_100, 47), (48_000, 43)] {
            let hf = FusionAblation::PhaseOnlyHf;
            let transition = FusionAblation::PhaseOnlyHfTransition;
            assert!(hf.retains_phase_fusion() && transition.retains_phase_fusion());
            assert!(!hf.uses_model_magnitude(boundary - 1, rate, 256, 0.5));
            assert!(!transition.uses_model_magnitude(boundary - 1, rate, 256, 0.5));
            assert!(hf.uses_model_magnitude(boundary, rate, 256, 0.0));
            assert!(!transition.uses_model_magnitude(boundary, rate, 256, 0.0));
            for mode in [hf, transition] {
                assert!(mode.uses_model_magnitude(boundary, rate, 256, 0.5));
                assert!(!mode.uses_model_magnitude(boundary, rate, 256, 1.0));
                assert_eq!(mode.as_str().parse::<FusionAblation>(), Ok(mode));
            }
        }
    }
}
