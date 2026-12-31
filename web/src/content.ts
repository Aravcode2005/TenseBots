export const GITHUB = 'https://github.com/Aravcode2005/TenseBots'

export const INTENTS: Record<string, { name: string; job: string }> = {
  CI_CD: { name: 'CI/CD', job: 'Builds, pipelines and releases' },
  IAM_SECURITY: { name: 'Access security', job: 'Users, roles and permissions' },
  OTHER: { name: 'Something else', job: 'Not a DevSecOps request' },
  MONITORING: { name: 'Monitoring', job: 'Metrics, logs and incidents' },
  NETWORK_SECURITY: { name: 'Network security', job: 'Firewalls, ports and exposure' },
  VULNERABILITY: { name: 'Vulnerabilities', job: 'CVEs, scans and dependencies' },
}

/** All from the held-out rows, except the last, which the model gets wrong. */
export const EXAMPLES = [
  { label: 'Uptime monitor', text: 'Is it possible to create an uptime monitor for the staging website?' },
  { label: 'Bastion host', text: 'Can you check if the bastion host is restricted to our office IP range?' },
  { label: 'Admission policies', text: 'Could you find users who can update Kubernetes admission policies for me?' },
  { label: 'Cache dependencies', text: 'Would you be able to update the pipeline to cache Python dependencies?' },
  { label: 'Instagram caption', text: 'Please help us generate a funny caption for my Instagram reel.' },
  { label: 'One it gets wrong', text: 'Alert me when latency goes high' },
]
