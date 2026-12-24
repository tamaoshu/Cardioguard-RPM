package ua.ztu.cardioguard.service;

import java.time.Clock;
import java.time.Duration;
import java.time.Instant;
import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.List;
import java.util.Optional;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;
import ua.ztu.cardioguard.config.CardioguardProperties;
import ua.ztu.cardioguard.domain.ClinicalAlert;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.dto.AlertDtos.AlertResponse;
import ua.ztu.cardioguard.dto.TelemetryDtos.AnalysisBlock;
import ua.ztu.cardioguard.dto.TelemetryDtos.ProcessedMessage;
import ua.ztu.cardioguard.dto.TelemetryDtos.RiskStatusPayload;
import ua.ztu.cardioguard.kafka.AlertEventProducer;
import ua.ztu.cardioguard.repository.ClinicalAlertRepository;
import ua.ztu.cardioguard.repository.PatientProfileRepository;
import ua.ztu.cardioguard.repository.UserRepository;
import ua.ztu.cardioguard.security.Auditable;
import ua.ztu.cardioguard.security.UserPrincipal;
import ua.ztu.cardioguard.websocket.TelemetryWsService;

@Service
public class AlertService {

    private static final Logger log = LoggerFactory.getLogger(AlertService.class);
    private static final long MAX_CLOCK_SKEW_MS = 60_000L;

    private final ClinicalAlertRepository clinicalAlertRepository;
    private final PatientProfileRepository patientProfileRepository;
    private final UserRepository userRepository;
    private final PatientService patientService;
    private final TelemetryWsService telemetryWsService;
    private final AlertEventProducer alertEventProducer;
    private final CardioguardProperties properties;
    private final Clock clock;
    private final ConcurrentHashMap<UUID, AtomicInteger> consecutiveCritical = new ConcurrentHashMap<>();

    public AlertService(
            ClinicalAlertRepository clinicalAlertRepository,
            PatientProfileRepository patientProfileRepository,
            UserRepository userRepository,
            PatientService patientService,
            TelemetryWsService telemetryWsService,
            AlertEventProducer alertEventProducer,
            CardioguardProperties properties,
            Clock clock
    ) {
        this.clinicalAlertRepository = clinicalAlertRepository;
        this.patientProfileRepository = patientProfileRepository;
        this.userRepository = userRepository;
        this.patientService = patientService;
        this.telemetryWsService = telemetryWsService;
        this.alertEventProducer = alertEventProducer;
        this.properties = properties;
        this.clock = clock;
    }

    @Transactional(readOnly = true)
    public List<AlertResponse> listForPatient(UUID patientId, UserPrincipal principal) {
        PatientProfile patient = patientService.loadOwned(patientId, principal);
        return clinicalAlertRepository.findByPatientIdOrderByCreatedAtDesc(patient.getId())
                .stream()
                .map(this::toResponse)
                .toList();
    }

    public void resetConsecutiveCritical(UUID telemetryToken) {
        consecutiveCritical.remove(telemetryToken);
    }

    @Transactional
    @Auditable(action = "ACK_ALERT", targetParam = "alertId")
    public AlertResponse acknowledge(UUID patientId, UUID alertId, UserPrincipal principal) {
        PatientProfile patient = patientService.loadOwned(patientId, principal);
        User user = userRepository.findById(principal.getId())
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.UNAUTHORIZED, "User not found"));
        int updated = clinicalAlertRepository.markAcknowledged(alertId, patient.getId(), user);
        if (updated == 0) {
            throw new ResponseStatusException(HttpStatus.NOT_FOUND, "Alert not found");
        }
        ClinicalAlert alert = clinicalAlertRepository.findByIdAndPatientId(alertId, patient.getId())
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.NOT_FOUND, "Alert not found"));
        return toResponse(alert);
    }

    @Transactional
    public void evaluateProcessed(ProcessedMessage message) {
        if (message.analysis() == null || !message.analysis().windowReady()) {
            return;
        }
        PatientProfile patient = patientProfileRepository
                .findByTelemetryToken(message.telemetryToken())
                .orElse(null);
        if (patient == null) {
            log.debug("No patient mapped for telemetry_token={}", message.telemetryToken());
            return;
        }

        AnalysisBlock analysis = message.analysis();
        double pArrhythmia = probability(analysis, "ARRHYTHMIA");
        double threshold = patient.getAlertThreshold();
        String risk = classifyRisk(analysis, pArrhythmia, threshold);

        telemetryWsService.publishRisk(new RiskStatusPayload(
                message.telemetryToken(),
                risk,
                pArrhythmia,
                threshold,
                analysis.sqi(),
                true
        ));

        AtomicInteger counter = consecutiveCritical.computeIfAbsent(
                message.telemetryToken(), t -> new AtomicInteger(0));
        if ("CRITICAL".equals(risk)) {
            int streak = counter.incrementAndGet();
            if (streak >= properties.alert().consecutiveWindows()) {
                OffsetDateTime eventTime = resolveEventTime(message.timestampMs());
                String detectedClass = analysis.predictedClass() != null
                        ? analysis.predictedClass() : "ARRHYTHMIA";
                long mergeGapMs = properties.alert().eventMergeGapSeconds() * 1000L;

                Optional<ClinicalAlert> latestOpt = clinicalAlertRepository
                        .findTopByPatientIdOrderByLastTriggeredAtDesc(patient.getId());
                if (latestOpt.isPresent() && canMerge(latestOpt.get(), eventTime, mergeGapMs)) {
                    UUID existingId = latestOpt.get().getId();
                    clinicalAlertRepository.recordRepeatTrigger(
                            existingId,
                            eventTime,
                            pArrhythmia,
                            analysis.hrBpm(),
                            analysis.sdnnMs(),
                            analysis.rmssdMs(),
                            analysis.sqi(),
                            detectedClass
                    );
                    ClinicalAlert updated = clinicalAlertRepository.findById(existingId)
                            .orElse(latestOpt.get());
                    telemetryWsService.publishAlert(toResponse(updated), message.telemetryToken());
                    log.info(
                            "Alert event updated id={} triggers={} token={}",
                            updated.getId(),
                            updated.getTriggerCount(),
                            message.telemetryToken()
                    );
                } else {
                    ClinicalAlert alert = new ClinicalAlert();
                    alert.setPatient(patient);
                    alert.setDetectedClass(detectedClass);
                    alert.setConfidence(pArrhythmia);
                    alert.setMaxConfidence(pArrhythmia);
                    alert.setHrBpm(analysis.hrBpm());
                    alert.setSdnnMs(analysis.sdnnMs());
                    alert.setRmssdMs(analysis.rmssdMs());
                    alert.setSqiScore(analysis.sqi());
                    alert.setAcknowledged(false);
                    alert.setCreatedAt(eventTime);
                    alert.setLastTriggeredAt(eventTime);
                    alert.setTriggerCount(1);
                    ClinicalAlert saved = clinicalAlertRepository.save(alert);
                    alertEventProducer.publish(saved, message.telemetryToken());
                    telemetryWsService.publishAlert(toResponse(saved), message.telemetryToken());
                    log.info(
                            "Critical alert event persisted id={} token={}",
                            saved.getId(),
                            message.telemetryToken()
                    );
                }
                counter.set(0);
            }
        } else {
            counter.set(0);
        }
    }

    private String classifyRisk(AnalysisBlock analysis, double pArrhythmia, double threshold) {
        double floor = properties.alert().preAlertFloor();
        if (analysis.alertBlocked() || analysis.sqi() < properties.alert().sqiMin()) {
            return "UNRELIABLE";
        }
        if (isPredictedNoise(analysis.predictedClass())) {
            return pArrhythmia < floor ? "NORMAL" : "PRE_ALERT";
        }
        if (pArrhythmia < floor) {
            return "NORMAL";
        }
        if (pArrhythmia < threshold) {
            return "PRE_ALERT";
        }
        return "CRITICAL";
    }

    private static boolean isPredictedNoise(String predictedClass) {
        return predictedClass != null && "NOISE".equalsIgnoreCase(predictedClass.trim());
    }

    private double probability(AnalysisBlock analysis, String key) {
        if (analysis.probabilities() == null) {
            return 0.0;
        }
        return analysis.probabilities().getOrDefault(key, 0.0);
    }

    private OffsetDateTime resolveEventTime(long timestampMs) {
        OffsetDateTime serverNow = OffsetDateTime.now(clock).withOffsetSameInstant(ZoneOffset.UTC);
        if (timestampMs <= 0L) {
            return serverNow;
        }
        OffsetDateTime messageTime = Instant.ofEpochMilli(timestampMs).atOffset(ZoneOffset.UTC);
        long skewMs = Math.abs(Duration.between(serverNow, messageTime).toMillis());
        if (skewMs <= MAX_CLOCK_SKEW_MS) {
            return messageTime;
        }
        log.warn(
                "Telemetry message timestamp={} differs from server time={} by {} ms (> {} ms); using server time",
                messageTime,
                serverNow,
                skewMs,
                MAX_CLOCK_SKEW_MS
        );
        return serverNow;
    }

    private static boolean canMerge(ClinicalAlert latest, OffsetDateTime eventTime, long mergeGapMs) {
        OffsetDateTime lastTriggered = latest.getLastTriggeredAt() != null
                ? latest.getLastTriggeredAt()
                : latest.getCreatedAt();
        if (lastTriggered == null) {
            return false;
        }
        long gapMs = Duration.between(lastTriggered, eventTime).toMillis();
        if (gapMs < 0L) {
            if (gapMs >= -mergeGapMs) {
                log.warn(
                        "Minor backward jitter detected: eventTime={} < lastTriggeredAt={} (gap={} ms) for alertId={}; merging into existing event",
                        eventTime,
                        lastTriggered,
                        gapMs,
                        latest.getId()
                );
                return true;
            }
            log.warn(
                    "Backward gap exceeds merge window: eventTime={} < lastTriggeredAt={} (gap={} ms) for alertId={}; creating new event",
                    eventTime,
                    lastTriggered,
                    gapMs,
                    latest.getId()
            );
            return false;
        }
        return gapMs <= mergeGapMs;
    }

    private AlertResponse toResponse(ClinicalAlert alert) {
        OffsetDateTime lastTriggered = alert.getLastTriggeredAt() != null
                ? alert.getLastTriggeredAt()
                : alert.getCreatedAt();
        int triggerCount = Math.max(1, alert.getTriggerCount());
        double maxConfidence = Math.max(alert.getMaxConfidence(), alert.getConfidence());
        return new AlertResponse(
                alert.getId(),
                alert.getPatient().getId(),
                alert.getDetectedClass(),
                alert.getConfidence(),
                alert.getHrBpm(),
                alert.getSdnnMs(),
                alert.getRmssdMs(),
                alert.getSqiScore(),
                alert.isAcknowledged(),
                alert.getCreatedAt(),
                lastTriggered,
                triggerCount,
                maxConfidence
        );
    }
}
