import { motion } from "framer-motion";

const Loader = () => {
  return (
    <motion.div
      className="loader-wrapper"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
    >
      <div className="loader"></div>
    </motion.div>
  );
};

export default Loader;