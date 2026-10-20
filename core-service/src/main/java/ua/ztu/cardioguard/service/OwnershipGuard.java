package ua.ztu.cardioguard.service;

import java.util.UUID;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Component;
import org.springframework.web.server.ResponseStatusException;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.Role;
import ua.ztu.cardioguard.security.UserPrincipal;

@Component
public class OwnershipGuard {

    public void requirePatientOwner(PatientProfile patient, UserPrincipal principal) {
        if (principal.getRole() == Role.ROLE_ADMIN) {
            return;
        }
        UUID doctorId = patient.getAssignedDoctor().getId();
        if (!doctorId.equals(principal.getId())) {
            throw new ResponseStatusException(HttpStatus.FORBIDDEN, "Access to patient denied");
        }
    }
}
