package ua.ztu.cardioguard.dto;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;
import java.util.List;
import java.util.Map;
import java.util.UUID;

public final class TelemetryDtos {

    private TelemetryDtos() {
    }

    public record GeneratorParams(
            Double bpm,
            @JsonProperty("rhythm_type") String rhythmType,
            @JsonProperty("noise_level") Double noiseLevel,
            @JsonProperty("baseline_drift") Boolean baselineDrift,
            String profile
    ) {
    }

    public record ControlRequest(
            @NotBlank String command,
            String mode,
            @Valid GeneratorParams params
    ) {
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    public record WaveformChunk(List<Double> raw, List<Double> filtered) {
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    public record AnalysisBlock(
            @JsonProperty("window_ready") boolean windowReady,
            @JsonProperty("hr_bpm") double hrBpm,
            @JsonProperty("sdnn_ms") double sdnnMs,
            @JsonProperty("rmssd_ms") double rmssdMs,
            double sqi,
            @JsonProperty("predicted_class") String predictedClass,
            Map<String, Double> probabilities,
            @JsonProperty("ground_truth_class") String groundTruthClass,
            @JsonProperty("is_match") Boolean isMatch,
            @JsonProperty("inference_latency_ms") double inferenceLatencyMs,
            @JsonProperty("alert_blocked") boolean alertBlocked,
            @JsonProperty("attention_weights") List<Double> attentionWeights
    ) {
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    public record ProcessedMessage(
            @JsonProperty("telemetry_token") UUID telemetryToken,
            @JsonProperty("timestamp_ms") long timestampMs,
            @JsonProperty("waveform_chunk") WaveformChunk waveformChunk,
            AnalysisBlock analysis,
            @JsonProperty("signal_source") String signalSource
    ) {
    }

    public record RiskStatusPayload(
            @JsonProperty("telemetry_token") UUID telemetryToken,
            @JsonProperty("risk_status") String riskStatus,
            @JsonProperty("p_arrhythmia") double pArrhythmia,
            double threshold,
            double sqi,
            @JsonProperty("window_ready") boolean windowReady
    ) {
    }
}
