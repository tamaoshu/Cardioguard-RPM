package ua.ztu.cardioguard.controller;

import java.util.List;
import java.util.UUID;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import ua.ztu.cardioguard.dto.AlertDtos.AlertResponse;
import ua.ztu.cardioguard.security.UserPrincipal;
import ua.ztu.cardioguard.service.AlertService;

@RestController
@RequestMapping("/api/patients/{patientId}/alerts")
public class AlertController {

    private final AlertService alertService;

    public AlertController(AlertService alertService) {
        this.alertService = alertService;
    }

    @GetMapping
    public List<AlertResponse> list(
            @PathVariable UUID patientId,
            @AuthenticationPrincipal UserPrincipal principal
    ) {
        return alertService.listForPatient(patientId, principal);
    }

    @PostMapping("/{alertId}/ack")
    public AlertResponse acknowledge(
            @PathVariable UUID patientId,
            @PathVariable UUID alertId,
            @AuthenticationPrincipal UserPrincipal principal
    ) {
        return alertService.acknowledge(patientId, alertId, principal);
    }
}
