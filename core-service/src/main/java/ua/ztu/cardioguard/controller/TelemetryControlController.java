package ua.ztu.cardioguard.controller;

import jakarta.validation.Valid;
import java.util.Map;
import java.util.UUID;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import ua.ztu.cardioguard.dto.TelemetryDtos.ControlRequest;
import ua.ztu.cardioguard.security.UserPrincipal;
import ua.ztu.cardioguard.service.GeneratorControlService;

@RestController
@RequestMapping("/api/telemetry")
public class TelemetryControlController {

    private final GeneratorControlService generatorControlService;

    public TelemetryControlController(GeneratorControlService generatorControlService) {
        this.generatorControlService = generatorControlService;
    }

    @PostMapping("/{patientId}/control")
    public Map<String, Object> control(
            @PathVariable UUID patientId,
            @Valid @RequestBody ControlRequest request,
            @AuthenticationPrincipal UserPrincipal principal
    ) {
        return generatorControlService.sendControl(patientId, request, principal);
    }
}
