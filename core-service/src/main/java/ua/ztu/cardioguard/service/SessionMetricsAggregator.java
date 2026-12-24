package ua.ztu.cardioguard.service;

import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.time.temporal.ChronoUnit;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.UUID;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.stereotype.Service;
import org.springframework.web.client.RestTemplate;
import ua.ztu.cardioguard.config.CardioguardProperties;
import ua.ztu.cardioguard.domain.ClinicalAlert;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.repository.ClinicalAlertRepository;
@Service
public class SessionMetricsAggregator {

    private static final Logger log = LoggerFactory.getLogger(SessionMetricsAggregator.class);

    private final ClinicalAlertRepository clinicalAlertRepository;
    private final CardioguardProperties properties;
    private final RestTemplate restTemplate;

    public SessionMetricsAggregator(
            ClinicalAlertRepository clinicalAlertRepository,
            CardioguardProperties properties,
            RestTemplate restTemplate
    ) {
        this.clinicalAlertRepository = clinicalAlertRepository;
        this.properties = properties;
        this.restTemplate = restTemplate;
    }

    public Map<String, Object> aggregate(PatientProfile patient, int sessionMinutes) {
        int minutes = Math.max(5, Math.min(sessionMinutes, 24 * 60));
        OffsetDateTime since = OffsetDateTime.now(ZoneOffset.UTC).minusMinutes(minutes);
        UUID token = patient.getTelemetryToken();

        Map<String, Object> fromInflux = queryInflux(token, minutes);
        if (!fromInflux.isEmpty() && asInt(fromInflux.get("window_count")) > 0) {
            fromInflux.put("telemetry_token", token.toString());
            fromInflux.put("session_duration_min", minutes);
            fromInflux.put("metrics_source", "influx");
            mergeAlertCounts(patient.getId(), since, fromInflux);
            return fromInflux;
        }

        Map<String, Object> fromAlerts = aggregateFromAlerts(patient.getId(), since, minutes);
        fromAlerts.put("telemetry_token", token.toString());
        fromAlerts.put("metrics_source", "clinical_alerts");
        return fromAlerts;
    }

    private void mergeAlertCounts(UUID patientId, OffsetDateTime since, Map<String, Object> target) {
        List<ClinicalAlert> alerts = clinicalAlertRepository
                .findByPatientIdAndLastTriggeredAtGreaterThanEqualOrderByCreatedAtAsc(patientId, since);
        int arrhythmia = 0;
        int noise = 0;
        int triggerSum = 0;
        for (ClinicalAlert alert : alerts) {
            triggerSum += Math.max(1, alert.getTriggerCount());
            String cls = alert.getDetectedClass() == null
                    ? ""
                    : alert.getDetectedClass().toUpperCase(Locale.ROOT);
            if (cls.contains("ARRHYTHMIA") || cls.contains("AFIB") || cls.contains("CRITICAL")) {
                arrhythmia++;
            } else if (cls.contains("NOISE") || cls.contains("UNRELIABLE")) {
                noise++;
            }
        }
        target.putIfAbsent("arrhythmia_episode_count", arrhythmia);
        target.putIfAbsent("noise_episode_count", noise);
        target.put("persisted_alert_count", alerts.size());
        target.put("persisted_alert_trigger_count", triggerSum);
    }

    private Map<String, Object> aggregateFromAlerts(UUID patientId, OffsetDateTime since, int minutes) {
        List<ClinicalAlert> alerts = clinicalAlertRepository
                .findByPatientIdAndLastTriggeredAtGreaterThanEqualOrderByCreatedAtAsc(patientId, since);
        Map<String, Object> out = new LinkedHashMap<>();
        int triggerSum = 0;
        for (ClinicalAlert alert : alerts) {
            triggerSum += Math.max(1, alert.getTriggerCount());
        }
        out.put("session_duration_min", minutes);
        out.put("window_count", alerts.size());
        out.put("persisted_alert_count", alerts.size());
        out.put("persisted_alert_trigger_count", triggerSum);

        if (alerts.isEmpty()) {
            out.put("hr_bpm_mean", 0.0);
            out.put("hr_bpm_min", 0.0);
            out.put("hr_bpm_max", 0.0);
            out.put("sdnn_ms_mean", 0.0);
            out.put("rmssd_ms_mean", 0.0);
            out.put("sqi_mean", 0.0);
            out.put("arrhythmia_episode_count", 0);
            out.put("noise_episode_count", 0);
            out.put("dominant_class", "UNKNOWN");
            return out;
        }

        double hrSum = 0;
        double hrMin = Double.POSITIVE_INFINITY;
        double hrMax = Double.NEGATIVE_INFINITY;
        double sdnnSum = 0;
        double rmssdSum = 0;
        double sqiSum = 0;
        int arrhythmia = 0;
        int noise = 0;
        Map<String, Integer> classCounts = new HashMap<>();

        for (ClinicalAlert alert : alerts) {
            hrSum += alert.getHrBpm();
            hrMin = Math.min(hrMin, alert.getHrBpm());
            hrMax = Math.max(hrMax, alert.getHrBpm());
            sdnnSum += alert.getSdnnMs();
            rmssdSum += alert.getRmssdMs();
            sqiSum += alert.getSqiScore();
            String cls = alert.getDetectedClass() == null ? "UNKNOWN" : alert.getDetectedClass();
            classCounts.merge(cls, 1, Integer::sum);
            String upper = cls.toUpperCase(Locale.ROOT);
            if (upper.contains("ARRHYTHMIA") || upper.contains("AFIB") || upper.contains("CRITICAL")) {
                arrhythmia++;
            } else if (upper.contains("NOISE") || upper.contains("UNRELIABLE")) {
                noise++;
            }
        }

        int n = alerts.size();
        out.put("hr_bpm_mean", round1(hrSum / n));
        out.put("hr_bpm_min", round1(hrMin));
        out.put("hr_bpm_max", round1(hrMax));
        out.put("sdnn_ms_mean", round1(sdnnSum / n));
        out.put("rmssd_ms_mean", round1(rmssdSum / n));
        out.put("sqi_mean", round2(sqiSum / n));
        out.put("arrhythmia_episode_count", arrhythmia);
        out.put("noise_episode_count", noise);
        out.put("dominant_class", dominantClass(classCounts));
        return out;
    }

    private Map<String, Object> queryInflux(UUID telemetryToken, int minutes) {
        CardioguardProperties.Influx influx = properties.influx();
        if (influx == null || influx.url() == null || influx.url().isBlank()) {
            return Map.of();
        }
        String flux = """
                from(bucket: "%s")
                  |> range(start: -%dm)
                  |> filter(fn: (r) => r._measurement == "cardiac_metrics")
                  |> filter(fn: (r) => r.telemetry_token == "%s")
                """.formatted(influx.bucket(), minutes, telemetryToken);

        try {
            HttpHeaders headers = new HttpHeaders();
            headers.setContentType(MediaType.valueOf("application/vnd.flux"));
            headers.setAccept(List.of(MediaType.TEXT_PLAIN, MediaType.ALL));
            headers.setBearerAuth(influx.token());
            String url = influx.url().replaceAll("/$", "") + "/api/v2/query?org=" + influx.org();
            HttpEntity<String> entity = new HttpEntity<>(flux, headers);
            ResponseEntity<String> response = restTemplate.postForEntity(url, entity, String.class);
            if (!response.getStatusCode().is2xxSuccessful() || response.getBody() == null) {
                return Map.of();
            }
            return parseInfluxCsv(response.getBody());
        } catch (Exception ex) {
            log.warn("Influx session metrics query failed: {}", ex.toString());
            return Map.of();
        }
    }

    private Map<String, Object> parseInfluxCsv(String csv) {
        String[] lines = csv.split("\\R");
        if (lines.length < 2) {
            return Map.of();
        }
        List<String> headers = new ArrayList<>();
        List<Double> hr = new ArrayList<>();
        List<Double> sdnn = new ArrayList<>();
        List<Double> rmssd = new ArrayList<>();
        List<Double> sqi = new ArrayList<>();
        Map<String, Integer> classCounts = new HashMap<>();
        OffsetDateTime firstTs = null;
        OffsetDateTime lastTs = null;

        for (String line : lines) {
            if (line.isBlank() || line.startsWith("#")) {
                continue;
            }
            String[] cols = line.split(",", -1);
            if (headers.isEmpty()) {
                for (String h : cols) {
                    headers.add(h.trim());
                }
                continue;
            }
            if (cols.length < headers.size()) {
                continue;
            }
            Map<String, String> row = new HashMap<>();
            for (int i = 0; i < headers.size(); i++) {
                row.put(headers.get(i), cols[i]);
            }
            String field = row.getOrDefault("_field", "");
            Double value = parseDouble(row.get("_value"));
            if ("hr_bpm".equals(field)) {
                String pred = row.getOrDefault("predicted_class", "UNKNOWN");
                if (pred == null || pred.isBlank()) {
                    pred = "UNKNOWN";
                }
                classCounts.merge(pred, 1, Integer::sum);
            }
            if (value != null) {
                switch (field) {
                    case "hr_bpm" -> hr.add(value);
                    case "sdnn" -> sdnn.add(value);
                    case "rmssd" -> rmssd.add(value);
                    case "sqi" -> sqi.add(value);
                    default -> {
                    }
                }
            }
            OffsetDateTime ts = parseTs(row.get("_time"));
            if (ts != null) {
                if (firstTs == null || ts.isBefore(firstTs)) {
                    firstTs = ts;
                }
                if (lastTs == null || ts.isAfter(lastTs)) {
                    lastTs = ts;
                }
            }
        }

        int windows = hr.size();
        if (windows == 0) {
            return Map.of();
        }

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("window_count", windows);
        out.put("hr_bpm_mean", mean(hr));
        out.put("hr_bpm_min", min(hr));
        out.put("hr_bpm_max", max(hr));
        out.put("sdnn_ms_mean", mean(sdnn));
        out.put("rmssd_ms_mean", mean(rmssd));
        out.put("sqi_mean", mean(sqi));
        out.put("dominant_class", dominantClass(classCounts));
        long arrhythmia = classCounts.entrySet().stream()
                .filter(e -> {
                    String key = e.getKey().toUpperCase(Locale.ROOT);
                    return key.contains("ARRHYTHMIA") || key.contains("AFIB");
                })
                .mapToInt(Map.Entry::getValue)
                .sum();
        long noise = classCounts.entrySet().stream()
                .filter(e -> {
                    String key = e.getKey().toUpperCase(Locale.ROOT);
                    return key.contains("NOISE") || key.contains("UNRELIABLE");
                })
                .mapToInt(Map.Entry::getValue)
                .sum();
        out.put("arrhythmia_episode_count", arrhythmia);
        out.put("noise_episode_count", noise);
        if (firstTs != null && lastTs != null) {
            out.put("observed_span_min", ChronoUnit.SECONDS.between(firstTs, lastTs) / 60.0);
        }
        return out;
    }

    private static String dominantClass(Map<String, Integer> counts) {
        return counts.entrySet().stream()
                .max(Map.Entry.comparingByValue())
                .map(Map.Entry::getKey)
                .orElse("UNKNOWN");
    }

    private static double mean(List<Double> values) {
        if (values.isEmpty()) {
            return 0.0;
        }
        double sum = 0;
        for (Double v : values) {
            sum += v;
        }
        return round2(sum / values.size());
    }

    private static double min(List<Double> values) {
        return values.stream().mapToDouble(Double::doubleValue).min().orElse(0.0);
    }

    private static double max(List<Double> values) {
        return values.stream().mapToDouble(Double::doubleValue).max().orElse(0.0);
    }

    private static double round1(double v) {
        return Math.round(v * 10.0) / 10.0;
    }

    private static double round2(double v) {
        return Math.round(v * 100.0) / 100.0;
    }

    private static int asInt(Object value) {
        if (value instanceof Number number) {
            return number.intValue();
        }
        return 0;
    }

    private static Double parseDouble(String raw) {
        if (raw == null || raw.isBlank()) {
            return null;
        }
        try {
            return Double.parseDouble(raw.trim());
        } catch (NumberFormatException ex) {
            return null;
        }
    }

    private static OffsetDateTime parseTs(String raw) {
        if (raw == null || raw.isBlank()) {
            return null;
        }
        try {
            return OffsetDateTime.parse(raw.trim());
        } catch (Exception ex) {
            return null;
        }
    }
}
