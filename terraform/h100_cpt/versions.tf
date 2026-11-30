# The H100 continued-pretraining machine (Dec 1-5, Nebius tenant Nebius-Academy-8dj, project
# alumni-grants). Its own folder = its own state file, so nothing here can touch node0 in
# ../ (the old tenant), and `terraform destroy` here removes only what this folder created.
terraform {
  required_version = ">= 1.5"
  required_providers {
    nebius = {
      source  = "nebius/nebius"
      version = ">= 0.6.67" # the version ../ already uses; it has reservation_policy
    }
  }
}

# Short-lived token: TF_VAR_nebius_token=$(nebius --profile academy iam get-access-token)
provider "nebius" {
  token = var.nebius_token
}

variable "nebius_token" {
  type      = string
  sensitive = true
}

variable "boot_disk_size_gb" {
  type        = number
  description = "Boot disk size. Set from the organiser's answer to the 1 TB request."
  default     = 1024
}
