package ua.ztu.cardioguard.support;

import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.UUID;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.condition.EnabledIf;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.kafka.test.context.EmbeddedKafka;
import org.springframework.security.crypto.password.PasswordEncoder;
import org.springframework.test.context.ActiveProfiles;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.test.web.servlet.MockMvc;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.Role;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.repository.AuditLogRepository;
import ua.ztu.cardioguard.repository.ClinicalAlertRepository;
import ua.ztu.cardioguard.repository.ClinicalReportRepository;
import ua.ztu.cardioguard.repository.PatientProfileRepository;
import ua.ztu.cardioguard.repository.UserRepository;
import ua.ztu.cardioguard.security.JwtService;
import ua.ztu.cardioguard.service.PiiCryptoService;

@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
@AutoConfigureMockMvc
@ActiveProfiles("test")
@EmbeddedKafka(
        partitions = 1,
        topics = {"telemetry.control", "telemetry.processed", "telemetry.alerts"},
        bootstrapServersProperty = "spring.kafka.bootstrap-servers"
)
@EnabledIf("ua.ztu.cardioguard.support.AbstractIntegrationTest#dockerAvailable")
public abstract class AbstractIntegrationTest {

    @BeforeAll
    static void startPostgres() {
        PostgresTestSupport.ensureStarted();
    }

    @DynamicPropertySource
    static void registerProperties(DynamicPropertyRegistry registry) {
        registry.add("spring.datasource.url", () -> PostgresTestSupport.JDBC_URL);
        registry.add("spring.datasource.username", () -> PostgresTestSupport.USERNAME);
        registry.add("spring.datasource.password", () -> PostgresTestSupport.PASSWORD);
        registry.add("spring.profiles.active", () -> "test");
    }

    public static boolean dockerAvailable() {
        try {
            Process process = new ProcessBuilder("docker", "version", "--format", "{{.Server.Version}}")
                    .redirectErrorStream(true)
                    .start();
            boolean finished = process.waitFor(20, java.util.concurrent.TimeUnit.SECONDS);
            return finished && process.exitValue() == 0;
        } catch (Exception ex) {
            return false;
        }
    }

    @Autowired
    protected MockMvc mockMvc;

    @Autowired
    protected UserRepository userRepository;

    @Autowired
    protected PatientProfileRepository patientProfileRepository;

    @Autowired
    protected ClinicalAlertRepository clinicalAlertRepository;

    @Autowired
    protected ClinicalReportRepository clinicalReportRepository;

    @Autowired
    protected AuditLogRepository auditLogRepository;

    @Autowired
    protected PasswordEncoder passwordEncoder;

    @Autowired
    protected PiiCryptoService piiCryptoService;

    @Autowired
    protected JwtService jwtService;

    @Autowired
    protected JdbcTemplate jdbcTemplate;

    @BeforeEach
    void cleanDatabase() {
        clinicalAlertRepository.deleteAll();
        clinicalReportRepository.deleteAll();

        jdbcTemplate.execute("TRUNCATE TABLE audit_logs RESTART IDENTITY");
        patientProfileRepository.deleteAll();
        userRepository.deleteAll();
    }

    protected User persistDoctor(String email, String password) {
        return persistUser(email, password, Role.ROLE_DOCTOR, "Doctor " + email);
    }

    protected User persistAdmin(String email, String password) {
        return persistUser(email, password, Role.ROLE_ADMIN, "Admin " + email);
    }

    protected User persistUser(String email, String password, Role role, String fullName) {
        User user = new User();
        user.setEmail(email);
        user.setPasswordHash(passwordEncoder.encode(password));
        user.setRole(role);
        user.setFullName(fullName);
        user.setCreatedAt(OffsetDateTime.now(ZoneOffset.UTC));
        return userRepository.save(user);
    }

    protected PatientProfile persistPatient(User doctor, String fullName, UUID telemetryToken) {
        PatientProfile patient = new PatientProfile();
        patient.setAssignedDoctor(doctor);
        patient.setTelemetryToken(telemetryToken != null ? telemetryToken : UUID.randomUUID());
        patient.setEncryptedFullName(piiCryptoService.encrypt(fullName));
        patient.setEncryptedMedicalHistory(piiCryptoService.encrypt("history"));
        patient.setBirthYear(1975);
        patient.setBiologicalSex("F");
        patient.setAlertThreshold(0.70);
        patient.setCreatedAt(OffsetDateTime.now(ZoneOffset.UTC));
        return patientProfileRepository.save(patient);
    }

    protected String bearer(User user) {
        return "Bearer " + jwtService.createAccessToken(user.getId(), user.getEmail(), user.getRole());
    }
}
