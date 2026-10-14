package ua.ztu.cardioguard;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.ConfigurationPropertiesScan;

@SpringBootApplication
@ConfigurationPropertiesScan
public class CardioGuardApplication {

    public static void main(String[] args) {
        SpringApplication.run(CardioGuardApplication.class, args);
    }
}
