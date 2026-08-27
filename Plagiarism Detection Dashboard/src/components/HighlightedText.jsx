import { Tooltip } from "react-tooltip";
import "react-tooltip/dist/react-tooltip.css";
import { motion } from "framer-motion";

const HighlightedText = ({
  text,
  passages,
}) => {
  const createHighlightedText = () => {
    const elements = [];

    let lastIndex = 0;

    passages.forEach((passage, index) => {
      if (passage.start_index > lastIndex) {
        elements.push(
          text.slice(
            lastIndex,
            passage.start_index
          )
        );
      }

      elements.push(
        <motion.span
          initial={{
            opacity: 0,
            scale: 0.95,
          }}
          animate={{
            opacity: 1,
            scale: 1,
          }}
          transition={{
            duration: 0.3,
          }}
          key={index}
          className="highlighted-part"
          data-tooltip-id={`tooltip-${index}`}
          data-tooltip-content={`Similarity ${(
            passage.similarity_score * 100
          ).toFixed(0)}%`}
        >
          {text.slice(
            passage.start_index,
            passage.end_index
          )}
        </motion.span>
      );

      lastIndex = passage.end_index;
    });

    if (lastIndex < text.length) {
      elements.push(
        text.slice(lastIndex)
      );
    }

    return elements;
  };

  return (
    <>
      <div className="highlighted-text">
        {createHighlightedText()}
      </div>

      {passages.map((passage, index) => (
        <Tooltip
          key={index}
          id={`tooltip-${index}`}
        />
      ))}
    </>
  );
};

export default HighlightedText;