import { motion } from "framer-motion";
import { FileSearch } from "lucide-react";

const SegmentCard = ({
  index,
  start,
  end,
  similarity,
}) => {
  return (
    <motion.div
      className="segment-card"
      whileHover={{
        scale: 1.03,
      }}
    >
      <div className="card-header">
        <FileSearch size={18} />

        <h3>Passage #{index + 1}</h3>
      </div>

      <p>From: {start}</p>

      <p>To: {end}</p>

      <p>
        Similarity:
        {" "}
        {(similarity * 100).toFixed(0)}%
      </p>
    </motion.div>
  );
};

export default SegmentCard;