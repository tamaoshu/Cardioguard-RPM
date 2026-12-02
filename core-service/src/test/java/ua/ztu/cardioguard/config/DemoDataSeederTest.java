package ua.ztu.cardioguard.config;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.UUID;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;
import org.springframework.boot.DefaultApplicationArguments;
import org.springframework.security.crypto.password.PasswordEncoder;
import ua.ztu.cardioguard.domain.PatientProfile;
import ua.ztu.cardioguard.domain.Role;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.repository.PatientProfileRepository;
import ua.ztu.cardioguard.repository.UserRepository;
import ua.ztu.cardioguard.service.PiiCryptoService;
import ua.ztu.cardioguard.support.TestFixtures;

class DemoDataSeederTest {

    private UserRepository userRepository;
    private PatientProfileRepository patientProfileRepository;
    private PasswordEncoder passwordEncoder;
    private PiiCryptoService piiCryptoService;

    @BeforeEach
    void setUp() {
        userRepository = mock(UserRepository.class);
        patientProfileRepository = mock(PatientProfileRepository.class);
        passwordEncoder = mock(PasswordEncoder.class);
        piiCryptoService = mock(PiiCryptoService.class);
        when(passwordEncoder.encode(anyString())).thenReturn("hashed");
        when(piiCryptoService.encrypt(anyString())).thenAnswer(inv -> inv.getArgument(0).toString().getBytes());
    }

    @Test
    void run_whenSeedDisabled_doesNothing() {
        DemoDataSeeder seeder = new DemoDataSeeder(
                TestFixtures.propertiesWithSeed(false, List.of()),
                userRepository,
                patientProfileRepository,
                passwordEncoder,
                piiCryptoService
        );

        seeder.run(new DefaultApplicationArguments());

        verify(userRepository, never()).findByEmailIgnoreCase(anyString());
        verify(patientProfileRepository, never()).save(any());
    }

    @Test
    void run_createsDoctorAndPatientsIncludingExtrasWithDefaults() {
        UUID extraToken = UUID.fromString("11111111-1111-1111-1111-111111111111");
        when(userRepository.findByEmailIgnoreCase("doctor@cardioguard.local")).thenReturn(Optional.empty());
        when(userRepository.save(any(User.class))).thenAnswer(inv -> {
            User user = inv.getArgument(0);
            user.setId(UUID.randomUUID());
            return user;
        });
        when(patientProfileRepository.existsByTelemetryToken(any(UUID.class))).thenReturn(false);
        when(patientProfileRepository.save(any(PatientProfile.class))).thenAnswer(inv -> inv.getArgument(0));

        List<CardioguardProperties.SeedPatient> extras = new ArrayList<>();
        extras.add(new CardioguardProperties.SeedPatient(null, extraToken, null, null, null, null));
        extras.add(null);
        extras.add(new CardioguardProperties.SeedPatient("Named", null, "hist", 1990, "F", 0.8));

        DemoDataSeeder seeder = new DemoDataSeeder(
                TestFixtures.propertiesWithSeed(true, extras),
                userRepository,
                patientProfileRepository,
                passwordEncoder,
                piiCryptoService
        );

        seeder.run(new DefaultApplicationArguments());

        ArgumentCaptor<User> userCaptor = ArgumentCaptor.forClass(User.class);
        verify(userRepository).save(userCaptor.capture());
        assertThat(userCaptor.getValue().getRole()).isEqualTo(Role.ROLE_DOCTOR);
        assertThat(userCaptor.getValue().getEmail()).isEqualTo("doctor@cardioguard.local");

        ArgumentCaptor<PatientProfile> patientCaptor = ArgumentCaptor.forClass(PatientProfile.class);
        verify(patientProfileRepository, org.mockito.Mockito.times(2)).save(patientCaptor.capture());
        List<PatientProfile> saved = patientCaptor.getAllValues();
        assertThat(saved).anyMatch(p -> TestFixtures.DEMO_TELEMETRY_TOKEN.equals(p.getTelemetryToken()));
        assertThat(saved).anyMatch(p -> extraToken.equals(p.getTelemetryToken()));
        assertThat(saved).anyMatch(p -> "U".equals(p.getBiologicalSex()));
    }

    @Test
    void run_skipsExistingPatients_andReusesDoctor() {
        User doctor = TestFixtures.user(UUID.randomUUID(), "doctor@cardioguard.local", Role.ROLE_DOCTOR);
        when(userRepository.findByEmailIgnoreCase("doctor@cardioguard.local")).thenReturn(Optional.of(doctor));
        when(patientProfileRepository.existsByTelemetryToken(any(UUID.class))).thenReturn(true);

        DemoDataSeeder seeder = new DemoDataSeeder(
                TestFixtures.propertiesWithSeed(true, List.of()),
                userRepository,
                patientProfileRepository,
                passwordEncoder,
                piiCryptoService
        );

        seeder.run(new DefaultApplicationArguments());

        verify(userRepository, never()).save(any());
        verify(patientProfileRepository, never()).save(any());
    }
}
