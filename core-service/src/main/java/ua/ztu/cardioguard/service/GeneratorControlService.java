package ua.ztu.cardioguard.service;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.dto.TelemetryDtos.ControlRequest;
import ua.ztu.cardioguard.kafka.ControlEventProducer;
import ua.ztu.cardioguard.security.Auditable;
import ua.ztu.cardioguard.security.UserPrincipal;

@Service
public class GeneratorControlService {

    private final PatientService patientService;
    private final ControlEventProducer controlEventProducer;

    public GeneratorControlService(
            PatientService patientService,
            ControlEventProducer controlEventProducer
    ) {
        this.patientService = patientService;
        this.controlEventProducer = controlEventProducer;
    }

    @Transactional(readOnly = true)
    @Auditable(action = "CHANGE_MONITORING_PARAMS", targetParam = "patientId")
    public Map<String, Object> sendControl(
            UUID patientId,
            ControlRequest request,
            UserPrincipal principal
    ) {
        PatientProfile patient = patientService.loadOwned(patientId, principal);
        controlEventProducer.publish(patient.getTelemetryToken(), request);
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("accepted", true);
        result.put("patientId", patientId);
        result.put("telemetryToken", patient.getTelemetryToken());
        result.put("command", request.command());
        result.put("mode", request.mode());
        return result;
    }
}
