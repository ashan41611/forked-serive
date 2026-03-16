import json
import logging.handlers
import os
from typing import Dict

from kafka import KafkaProducer

LOGGER_ADDRESS = os.path.expandvars(os.getenv("LOGGING_ADDRESS"))
LOGGER_LEVEL = os.getenv("LOGGING_LEVEL")
logging_level = getattr(logging, LOGGER_LEVEL, logging.INFO)

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.handlers.HTTPHandler("{}".format(LOGGER_ADDRESS), "/log", "POST"),
                              logging.StreamHandler()])
# Create the logger
logger = logging.getLogger("dubbing.ai." + __package__ + "." + __name__)
logger.setLevel(logging_level)

# region Kafka
KAFKA_BROKER_ADDRESS = os.getenv("KAFKA_BROKER_ADDRESS")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC")


def kafka_writer(request_id: str, response: Dict) -> None:
    producer = kafka_producer_configurer()

    send_msg_to_kafka(request_id, response, producer)
    return


def kafka_producer_configurer() -> KafkaProducer:
    producer = KafkaProducer(
        bootstrap_servers=[KAFKA_BROKER_ADDRESS],
        # Serializes Python Dict to JSON string, then to bytes
        value_serializer=lambda v: json.dumps(v).encode('utf-8'),
        # Add other configurations if needed (e.g., security)
        acks='all',  # For stronger delivery guarantees
        retries=3,  # Number of retries
        max_request_size=10 * 1024 * 1024,  # 20 MB
        buffer_memory=64 * 1024 * 1024,  # 64 MB buffer memory
    )
    return producer


def send_msg_to_kafka(request_id: str, response: Dict, producer: KafkaProducer):
    try:
        logger.debug(f"{request_id} Attempting to send message to topic '{KAFKA_TOPIC}': {response}")

        future = producer.send(KAFKA_TOPIC, value=response)

        record_metadata = future.get(timeout=10)  # Adjust timeout as needed

        logger.info(f"{request_id} Message successfully sent to Kafka topic '{record_metadata.topic}', "
                    f"partition {record_metadata.partition}, offset {record_metadata.offset}")
    except Exception as e:
        logger.critical(f"{request_id} Error sending message to Kafka: {e}")

    finally:
        # Ensure all buffered records are sent before exiting
        if 'producer' in locals() and producer:
            logger.info("Flushing and closing Kafka producer.")
            producer.flush(timeout=5)
            producer.close(timeout=5)


# endregion

# region MongoDB
def mongodb_writer(request_id: str, response: Dict) -> None:
    # TODO
    pass
# endregion
