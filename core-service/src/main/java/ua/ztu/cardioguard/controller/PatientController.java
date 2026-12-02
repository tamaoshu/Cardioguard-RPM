package ua.ztu.cardioguard.controller;

import jakarta.validation.Valid;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PatchMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import ua.ztu.cardioguard.dto.PatientDtos.CreatePatientRequest;
import ua.ztu.cardioguard.dto.PatientDtos.PatientResponse;
import ua.ztu.cardioguard.dto.PatientDtos.PatientSummaryResponse;
import ua.ztu.cardioguard.dto.PatientDtos.UpdateThresholdRequest;
import ua.ztu.cardioguard.security.UserPrincipal;
import ua.ztu.cardioguard.service.AlertService;
import ua.ztu.cardioguard.service.DemoPatientResetService;
import ua.ztu.cardioguard.service.PatientService;

@RestController
@RequestMapping("/api/patients")
public class PatientController {

    private final PatientService patientService;
    private final DemoPatientResetService demoPatientResetService;
    private final AlertService alertService;

    public PatientController(
            PatientService patientService,
            DemoPatientResetService demoPatientResetService,
            AlertService alertService
    ) {
        this.patientService = patientService;
        this.demoPatientResetService = demoPatientResetService;
        this.alertService = alertService;
    }

    @GetMapping
    public List<PatientSummaryResponse> list(@AuthenticationPrincipal UserPrincipal principal) {
        return patientService.listForDoctor(principal);
    }

    @PostMapping
    public PatientResponse create(
            @Valid @RequestBody CreatePatientRequest request,
            @AuthenticationPrincipal UserPrincipal principal
    ) {
        return patientService.create(request, principal);
    }

    @GetMapping("/{patientId}")
    public PatientResponse get(
            @PathVariable UUID patientId,
            @AuthenticationPrincipal UserPrincipal principal
    ) {
        return patientService.getPatient(patientId, principal);
    }

    @PatchMapping("/{patientId}/threshold")
    public PatientResponse updateThreshold(
            @PathVariable UUID patientId,
            @Valid @RequestBody UpdateThresholdRequest request,
            @AuthenticationPrincipal UserPrincipal principal
    ) {
        return patientService.updateThreshold(patientId, request, principal);
    }

    @DeleteMapping("/{patientId}")
    public Map<String, Object> delete(
            @PathVariable UUID patientId,
            @AuthenticationPrincipal UserPrincipal principal
    ) {
        Map<String, Object> result = patientService.delete(patientId, principal);
        Object token = result.get("telemetryToken");
        if (token instanceof UUID telemetryToken) {
            alertService.resetConsecutiveCritical(telemetryToken);
        }
        return result;
    }

    @DeleteMapping("/{patientId}/demo-records")
    public Map<String, Object> clearDemoRecords(
            @PathVariable UUID patientId,
            @AuthenticationPrincipal UserPrincipal principal
    ) {
        return demoPatientResetService.clearDemoRecords(patientId, principal);
    }
}
