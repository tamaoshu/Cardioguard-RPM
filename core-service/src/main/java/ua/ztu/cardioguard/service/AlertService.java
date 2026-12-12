package ua.ztu.cardioguard.service;

import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.List;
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

    private final ClinicalAlertRepository clinicalAlertRepository;
    private final PatientProfileRepository patientProfileRepository;
    private final UserRepository userRepository;
    private final PatientService patientService;
    private final TelemetryWsService telemetryWsService;
    private final AlertEventProducer alertEventProducer;
    private final CardioguardProperties properties;
    private final ConcurrentHashMap<UUID, AtomicInteger> consecutiveCritical = new ConcurrentHashMap<>();

    public AlertService(
            ClinicalAlertRepository clinicalAlertRepository,
            PatientProfileRepository patientProfileRepository,
            UserRepository userRepository,
            PatientService patientService,
            TelemetryWsService telemetryWsService,
            AlertEventProducer alertEventProducer,
            CardioguardProperties properties
    ) {
        this.clinicalAlertRepository = clinicalAlertRepository;
        this.patientProfileRepository = patientProfileRepository;
        this.userRepository = userRepository;
        this.patientService = patientService;
        this.telemetryWsService = telemetryWsService;
        this.alertEventProducer = alertEventProducer;
        this.properties = properties;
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
        ClinicalAlert alert = clinicalAlertRepository.findByIdAndPatientId(alertId, patient.getId())
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.NOT_FOUND, "Alert not found"));
        User user = userRepository.findById(principal.getId())
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.UNAUTHORIZED, "User not found"));
        alert.setAcknowledged(true);
        alert.setAcknowledgedBy(user);
        return toResponse(clinicalAlertRepository.save(alert));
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
                ClinicalAlert alert = new ClinicalAlert();
                alert.setPatient(patient);
                alert.setDetectedClass(analysis.predictedClass() != null
                        ? analysis.predictedClass() : "ARRHYTHMIA");
                alert.setConfidence(pArrhythmia);
                alert.setHrBpm(analysis.hrBpm());
                alert.setSdnnMs(analysis.sdnnMs());
                alert.setRmssdMs(analysis.rmssdMs());
                alert.setSqiScore(analysis.sqi());
                alert.setAcknowledged(false);
                alert.setCreatedAt(OffsetDateTime.now(ZoneOffset.UTC));
                ClinicalAlert saved = clinicalAlertRepository.save(alert);
                alertEventProducer.publish(saved, message.telemetryToken());
                telemetryWsService.publishAlert(toResponse(saved), message.telemetryToken());
                counter.set(0);
                log.info(
                        "Critical alert persisted id={} token={}",
                        saved.getId(),
                        message.telemetryToken()
                );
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
        // Noise windows must never become CRITICAL (resets consecutive streak).
        if (isPredictedNoise(analysis.predictedClass())) {
            return pArrhythmia < floor ? "NORMAL" : "PRE_ALERT";
        }
        // Explicit priority: NORMAL below floor, then PRE_ALERT below θ,
        // CRITICAL only when p >= max(θ, floor) so θ < floor cannot empty PRE_ALERT
        // into an overlapping CRITICAL band.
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

    private AlertResponse toResponse(ClinicalAlert alert) {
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
                alert.getCreatedAt()
        );
    }
}
