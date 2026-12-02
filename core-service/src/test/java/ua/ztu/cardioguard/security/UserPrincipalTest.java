package ua.ztu.cardioguard.security;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.UUID;
import org.junit.jupiter.api.Test;
import ua.ztu.cardioguard.domain.Role;
import ua.ztu.cardioguard.domain.User;
import ua.ztu.cardioguard.support.TestFixtures;

class UserPrincipalTest {

    @Test
    void from_mapsUserFieldsAndAuthorities() {
        User user = TestFixtures.user(UUID.randomUUID(), "doc@test.local", Role.ROLE_DOCTOR);
        UserPrincipal principal = UserPrincipal.from(user);

        assertThat(principal.getId()).isEqualTo(user.getId());
        assertThat(principal.getUsername()).isEqualTo("doc@test.local");
        assertThat(principal.getPassword()).isEqualTo(user.getPasswordHash());
        assertThat(principal.getRole()).isEqualTo(Role.ROLE_DOCTOR);
        assertThat(principal.getAuthorities())
                .extracting(Object::toString)
                .containsExactly("ROLE_DOCTOR");
        assertThat(principal.isAccountNonExpired()).isTrue();
        assertThat(principal.isAccountNonLocked()).isTrue();
        assertThat(principal.isCredentialsNonExpired()).isTrue();
        assertThat(principal.isEnabled()).isTrue();
    }
}
