package ua.ztu.cardioguard.config;

import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.UUID;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.boot.ApplicationArguments;
import org.springframework.boot.ApplicationRunner;
import org.springframework.security.crypto.password.PasswordEncoder;
import org.springframework.stereotype.Component;
import org.springframework.transaction.annotation.Transactional;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.Role;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.repository.PatientProfileRepository;
import ua.ztu.cardioguard.repository.UserRepository;
import ua.ztu.cardioguard.service.PiiCryptoService;

@Component
public class DemoDataSeeder implements ApplicationRunner {

    private static final Logger log = LoggerFactory.getLogger(DemoDataSeeder.class);

    private final CardioguardProperties properties;
    private final UserRepository userRepository;
    private final PatientProfileRepository patientProfileRepository;
    private final PasswordEncoder passwordEncoder;
    private final PiiCryptoService piiCryptoService;

    public DemoDataSeeder(
            CardioguardProperties properties,
            UserRepository userRepository,
            PatientProfileRepository patientProfileRepository,
            PasswordEncoder passwordEncoder,
            PiiCryptoService piiCryptoService
    ) {
        this.properties = properties;
        this.userRepository = userRepository;
        this.patientProfileRepository = patientProfileRepository;
        this.passwordEncoder = passwordEncoder;
        this.piiCryptoService = piiCryptoService;
    }

    @Override
    @Transactional
    public void run(ApplicationArguments args) {
        if (!properties.seed().enabled()) {
            return;
        }
        User doctor = userRepository.findByEmailIgnoreCase(properties.seed().doctorEmail())
                .orElseGet(this::createDoctor);

        UUID token = properties.seed().patientTelemetryToken();
        if (!patientProfileRepository.existsByTelemetryToken(token)) {
            PatientProfile patient = new PatientProfile();
            patient.setAssignedDoctor(doctor);
            patient.setTelemetryToken(token);
            patient.setEncryptedFullName(piiCryptoService.encrypt(properties.seed().patientFullName()));
            patient.setEncryptedMedicalHistory(piiCryptoService.encrypt("Demo history: sinus rhythm baseline"));
            patient.setBirthYear(1978);
            patient.setBiologicalSex("M");
            patient.setAlertThreshold(0.70);
            patient.setCreatedAt(OffsetDateTime.now(ZoneOffset.UTC));
            patientProfileRepository.save(patient);
            log.info("Seeded demo patient telemetry_token={}", token);
        }
    }

    private User createDoctor() {
        User user = new User();
        user.setEmail(properties.seed().doctorEmail());
        user.setPasswordHash(passwordEncoder.encode(properties.seed().doctorPassword()));
        user.setRole(Role.ROLE_DOCTOR);
        user.setFullName(properties.seed().doctorName());
        user.setCreatedAt(OffsetDateTime.now(ZoneOffset.UTC));
        User saved = userRepository.save(user);
        log.info("Seeded demo doctor email={}", saved.getEmail());
        return saved;
    }
}
