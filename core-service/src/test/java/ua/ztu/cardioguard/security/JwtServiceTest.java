package ua.ztu.cardioguard.security;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import io.jsonwebtoken.Claims;
import io.jsonwebtoken.ExpiredJwtException;
import io.jsonwebtoken.Jwts;
import io.jsonwebtoken.security.Keys;
import java.nio.charset.StandardCharsets;
import java.time.Instant;
import java.util.Date;
import java.util.UUID;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import ua.ztu.cardioguard.config.CardioguardProperties;
import ua.ztu.cardioguard.domain.Role;
import ua.ztu.cardioguard.support.TestFixtures;

class JwtServiceTest {

    private JwtService jwtService;
    private CardioguardProperties properties;

    @BeforeEach
    void setUp() {
        properties = TestFixtures.properties();
        jwtService = new JwtService(properties);
    }

    @Test
    void createAccessToken_containsClaimsAndTypeAccess() {
        UUID userId = UUID.randomUUID();
        String token = jwtService.createAccessToken(userId, "doc@test.local", Role.ROLE_DOCTOR);

        Claims claims = jwtService.parse(token);
        assertThat(jwtService.userId(claims)).isEqualTo(userId);
        assertThat(claims.get("email", String.class)).isEqualTo("doc@test.local");
        assertThat(claims.get("role", String.class)).isEqualTo("ROLE_DOCTOR");
        assertThat(jwtService.isAccessToken(claims)).isTrue();
        assertThat(jwtService.isRefreshToken(claims)).isFalse();
    }

    @Test
    void createRefreshToken_isRefreshTypeWithoutRole() {
        UUID userId = UUID.randomUUID();
        String token = jwtService.createRefreshToken(userId);

        Claims claims = jwtService.parse(token);
        assertThat(jwtService.userId(claims)).isEqualTo(userId);
        assertThat(jwtService.isRefreshToken(claims)).isTrue();
        assertThat(jwtService.isAccessToken(claims)).isFalse();
        assertThat(claims.get("role")).isNull();
    }

    @Test
    void parse_rejectsTamperedToken() {
        String token = jwtService.createAccessToken(UUID.randomUUID(), "a@b.c", Role.ROLE_ADMIN);
        String tampered = token.substring(0, token.length() - 4) + "xxxx";

        assertThatThrownBy(() -> jwtService.parse(tampered)).isInstanceOf(Exception.class);
    }

    @Test
    void parse_rejectsExpiredToken() {
        Instant past = Instant.now().minusSeconds(3600);
        String expired = Jwts.builder()
                .subject(UUID.randomUUID().toString())
                .claim("type", "access")
                .issuedAt(Date.from(past.minusSeconds(60)))
                .expiration(Date.from(past))
                .signWith(Keys.hmacShaKeyFor(
                        properties.jwt().secret().getBytes(StandardCharsets.UTF_8)))
                .compact();

        assertThatThrownBy(() -> jwtService.parse(expired)).isInstanceOf(ExpiredJwtException.class);
    }

    @Test
    void constructor_rejectsShortSecret() {
        CardioguardProperties bad = new CardioguardProperties(
                "key",
                new CardioguardProperties.Jwt("short", 15, 24, "refresh_token"),
                properties.cors(),
                properties.alert(),
                properties.seed(),
                properties.aiDsp(),
                properties.influx(),
                properties.soap()
        );
        assertThatThrownBy(() -> new JwtService(bad))
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining("32 bytes");
    }
}
