package com.dwisusanto.semanticsearch.config;

import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

import io.milvus.v2.client.ConnectConfig;
import io.milvus.v2.client.MilvusClientV2;
import lombok.extern.slf4j.Slf4j;

/**
 * Builds the Milvus client once and hands it to the rest of the application.
 *
 * <p>The client holds a gRPC channel, so it is a singleton rather than something
 * created per request. {@code destroyMethod} closes the channel on shutdown instead
 * of leaving it to the garbage collector.
 */
@Slf4j
@Configuration
@EnableConfigurationProperties(MilvusProperties.class)
public class MilvusConfig {

    @Bean(destroyMethod = "close")
    public MilvusClientV2 milvusClient(MilvusProperties properties) {
        log.info("Connecting to Milvus at {}", properties.getUri());

        ConnectConfig connectConfig = ConnectConfig.builder()
                .uri(properties.getUri())
                .token(properties.getToken())
                .connectTimeoutMs(properties.getConnectTimeoutMs())
                .build();

        return new MilvusClientV2(connectConfig);
    }
}
