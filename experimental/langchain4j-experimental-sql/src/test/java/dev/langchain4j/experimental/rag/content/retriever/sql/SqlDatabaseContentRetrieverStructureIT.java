package dev.langchain4j.experimental.rag.content.retriever.sql;

import static org.assertj.core.api.Assertions.assertThat;

import dev.langchain4j.data.message.SystemMessage;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.rag.query.Query;
import dev.langchain4j.test.mock.MockChatModel;
import java.sql.Connection;
import java.sql.SQLException;
import java.sql.Statement;
import org.junit.jupiter.api.Test;
import org.postgresql.ds.PGSimpleDataSource;
import org.testcontainers.containers.PostgreSQLContainer;
import org.testcontainers.junit.jupiter.Container;
import org.testcontainers.junit.jupiter.Testcontainers;
import org.testcontainers.utility.DockerImageName;

@Testcontainers
class SqlDatabaseContentRetrieverStructureIT {

    @Container
    PostgreSQLContainer<?> postgres = new PostgreSQLContainer<>(DockerImageName.parse("postgres:latest"));

    @Test
    void should_describe_every_table_with_its_own_columns_and_keys() throws SQLException {
        // given
        execute("""
                CREATE TABLE order_item (id INT PRIMARY KEY, product TEXT);
                CREATE TABLE orderXitem (legacy_code INT PRIMARY KEY);
                COMMENT ON TABLE order_item IS 'items';

                CREATE SCHEMA archive;
                CREATE TABLE archive.customer (archive_id INT PRIMARY KEY);
                CREATE TABLE customer (id INT PRIMARY KEY, order_item_id INT REFERENCES order_item (id));
                """);

        // when
        String structure = databaseStructure();

        // then
        assertThat(structure.split("CREATE TABLE "))
                .extracting(String::strip)
                .containsExactlyInAnyOrder("", """
                        order_item (
                          id int4(10) NOT NULL PRIMARY KEY,
                          product text(2147483647) NULL);
                        COMMENT ON TABLE order_item IS 'items';""", """
                        orderxitem (
                          legacy_code int4(10) NOT NULL PRIMARY KEY);""", """
                        customer (
                          archive_id int4(10) NOT NULL PRIMARY KEY);""", """
                        customer (
                          id int4(10) NOT NULL PRIMARY KEY,
                          order_item_id int4(10) NULL,
                          FOREIGN KEY (order_item_id) REFERENCES order_item(id));""");
    }

    private String databaseStructure() {
        MockChatModel chatModel = MockChatModel.thatResponds("no SQL");
        SqlDatabaseContentRetriever.builder()
                .dataSource(dataSource())
                .chatModel(chatModel)
                .build()
                .retrieve(Query.from("question"));
        ChatRequest request = chatModel.requests().get(0);
        String prompt = ((SystemMessage) request.messages().get(0)).text();
        return prompt.substring(prompt.indexOf("CREATE TABLE "), prompt.indexOf("If a user asks"));
    }

    private void execute(String sql) throws SQLException {
        try (Connection connection = dataSource().getConnection();
                Statement statement = connection.createStatement()) {
            statement.execute(sql);
        }
    }

    private PGSimpleDataSource dataSource() {
        PGSimpleDataSource dataSource = new PGSimpleDataSource();
        dataSource.setUrl(postgres.getJdbcUrl());
        dataSource.setUser(postgres.getUsername());
        dataSource.setPassword(postgres.getPassword());
        return dataSource;
    }
}
