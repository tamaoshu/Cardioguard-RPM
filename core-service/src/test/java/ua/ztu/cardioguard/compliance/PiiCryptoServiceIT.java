package ua.ztu.cardioguard.compliance;

import static org.assertj.core.api.Assertions.assertThat;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.jdbc.core.JdbcTemplate;
import ua.ztu.cardioguard.support.AbstractIntegrationTest;

class PiiCryptoServiceIT extends AbstractIntegrationTest {

    @Autowired
    private JdbcTemplate jdbcTemplate;

    @Test
    void encryptDecrypt_roundTrip() {
        String plaintext = "Олена Коваленко";
        byte[] cipher = piiCryptoService.encrypt(plaintext);

        assertThat(cipher).isNotNull();
        assertThat(cipher).isNotEqualTo(plaintext.getBytes());
        assertThat(piiCryptoService.decrypt(cipher)).isEqualTo(plaintext);
    }

    @Test
    void encrypt_nullSafe() {
        assertThat(piiCryptoService.encrypt(null)).isNull();
        assertThat(piiCryptoService.decrypt(null)).isNull();
        assertThat(piiCryptoService.decrypt(new byte[0])).isNull();
    }

    @Test
    void encryptedBytes_doNotContainPlaintext() {
        byte[] cipher = piiCryptoService.encrypt("Sensitive Name");
        String escaped = jdbcTemplate.queryForObject(
                "SELECT encode(?, 'escape')",
                String.class,
                (Object) cipher
        );
        assertThat(escaped).doesNotContain("Sensitive Name");
        assertThat(cipher.length).isGreaterThan(16);
    }
}
