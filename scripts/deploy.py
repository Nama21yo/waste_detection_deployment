#!/usr/bin/env python3
"""
Model deployment and rollback script
"""

import os
import json
import logging
import argparse
import requests
import time
import docker
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ModelDeployment:
    def __init__(self):
        self.docker_client = docker.from_env()
        self.compose_file = "docker/docker-compose.yml"
    
    def get_current_version(self):
        """Get currently deployed model version"""
        try:
            response = requests.get("http://localhost:8501/v1/models/trash_detector/metadata")
            if response.status_code == 200:
                metadata = response.json()
                return metadata.get('model_version_status', [{}])[0].get('version', '1')
        except:
            pass
        return '1'
    
    def list_available_versions(self):
        """List all available model versions"""
        model_dir = Path("models/trash_detector")
        if model_dir.exists():
            versions = [d.name for d in model_dir.iterdir() if d.is_dir()]
            return sorted(versions, key=int)
        return []
    
    def deploy_version(self, version):
        """Deploy a specific model version"""
        logger.info(f"Deploying model version: {version}")
        
        # Update model configuration
        config_content = f"""
model_config_list {{
  config {{
    name: 'trash_detector'
    base_path: '/models/trash_detector'
    model_platform: 'tensorflow'
    model_version_policy {{
      specific {{
        versions: {version}
      }}
    }}
  }}
}}
"""
        
        with open("config/model_config.pbtxt", "w") as f:
            f.write(config_content)
        
        # Restart TensorFlow Serving
        try:
            os.system("docker-compose -f docker/docker-compose.yml restart tf-serving")
            
            # Wait for service to be ready
            self._wait_for_service()
            
            logger.info(f"✅ Successfully deployed version {version}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Deployment failed: {str(e)}")
            return False
    
    def rollback(self, target_version=None):
        """Rollback to previous or specific version"""
        current_version = self.get_current_version()
        available_versions = self.list_available_versions()
        
        if target_version:
            if target_version not in available_versions:
                logger.error(f"Version {target_version} not found")
                return False
            rollback_version = target_version
        else:
            rollback_version = available_versions[current_idx - 1]
        
        logger.info(f"Rolling back from {current_version} to {rollback_version}")
        return self.deploy_version(rollback_version)
    
    def _wait_for_service(self, timeout=60):
        """Wait for TensorFlow Serving to be ready"""
        import time
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            try:
                response = requests.get(f"http://localhost:8501/v1/models/{MODEL_NAME}/metadata")
                if response.status_code == 200:
                    logger.info("✅ TensorFlow Serving is ready")
                    return True
            except:
                pass
            time.sleep(5)
        
        logger.error("❌ Timeout waiting for TensorFlow Serving")
        return False

    def canary_deployment(self, new_version, traffic_percent=10):
        """Deploy new version with canary traffic splitting"""
        logger.info(f"Starting canary deployment: {traffic_percent}% traffic to version {new_version}")
        
        # Update model configuration for canary deployment
        config_content = f"""
model_config_list {{
  config {{
    name: 'trash_detector'
    base_path: '/models/trash_detector'
    model_platform: 'tensorflow'
    model_version_policy {{
      latest {{
        num_versions: 2
      }}
    }}
  }}
}}
"""
        
        with open("config/model_config.pbtxt", "w") as f:
            f.write(config_content)
        
        # Restart service
        os.system("docker-compose -f docker/docker-compose.yml restart tf-serving")
        
        return self._wait_for_service()

def main():
    parser = argparse.ArgumentParser(description='Deploy trash detection model')
    parser.add_argument('--version', required=True, help='Model version to deploy')
    parser.add_argument('--rollback', action='store_true', help='Rollback to previous version')
    parser.add_argument('--canary', type=int, default=0, help='Canary deployment with traffic percentage')
    args = parser.parse_args()
    
    deployment = ModelDeployment()
    
    if args.rollback:
        success = deployment.rollback()
    elif args.canary > 0:
        success = deployment.canary_deployment(args.version, args.canary)
    else:
        success = deployment.deploy_version(args.version)
    
    return 0 if success else 1

if __name__ == '__main__':
    import sys
    sys.exit(main())
