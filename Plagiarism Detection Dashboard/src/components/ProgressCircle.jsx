import {
  CircularProgressbar,
  buildStyles,
} from "react-circular-progressbar";

import "react-circular-progressbar/dist/styles.css";

const ProgressCircle = ({
  percentage,
}) => {
  return (
    <div
      style={{
        width: 220,
        height: 220,
      }}
    >
      <CircularProgressbar
        value={percentage}
        text={`${percentage}%`}
        styles={buildStyles({
          textColor: "#fff",
          pathColor: "#8b5cf6",
          trailColor: "#1e293b",
        })}
      />
    </div>
  );
};

export default ProgressCircle;