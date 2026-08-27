import ProgressCircle from "./ProgressCircle";
import SegmentCard from "./SegmentCard";
import HighlightedText from "./HighlightedText";
import { motion } from "framer-motion";

const ResultsDashboard = ({
  result,
  onReset,
}) => {
  return (
    <motion.div
        transition={{
            duration: 0.6,
            ease: "easeOut"
        }}
        className="results-layout"
        initial={{ opacity: 0, y: 25 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
    >

      <div className="left-panel">
        <ProgressCircle
          percentage={
            result.plagiarism_percentage
          }
        />

        <div className="cards-list">
          {result.detected_passages.map(
            (item, index) => (
              <SegmentCard
                key={index}
                index={index}
                start={item.start_index}
                end={item.end_index}
                similarity={
                  item.similarity_score
                }
              />
            )
          )}
        </div>

        <button onClick={onReset}>
          New Analysis
        </button>
      </div>

      <div className="right-panel">
        <h2 className="highlight-title">
        Highlighted Text
        </h2>

        <HighlightedText
          text={
            result.suspicious_full_text
          }
          passages={
            result.detected_passages
          }
        />
      </div>

    </motion.div>
  );
};

export default ResultsDashboard;